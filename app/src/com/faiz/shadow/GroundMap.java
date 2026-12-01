package com.faiz.shadow;

import android.content.Context;
import android.graphics.*;
import android.view.View;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Top-down view: the camera at the bottom, range rings in metres, shadows on the ground, a ring where a caster stands. */
public class GroundMap extends View {
    static final class Mark {
        final Geo.Spot spot; final char name; final boolean hidden;
        Mark(Geo.Spot spot, char name, boolean hidden) { this.spot = spot; this.name = name; this.hidden = hidden; }

        /** "≥1.2 m tall · 4.1 m": a covered or cut-off shadow only bounds the height from below. */
        String describe() {
            String d = String.format(Locale.US, "%.1f m away", spot.distance);
            if (Double.isNaN(spot.height)) return d;
            // buildings, walls and merged shadows: a height would be meaningless for finding people or cars
            if (spot.height > 4) return "too big to size · " + d;
            return String.format(Locale.US, "%s%.1f m tall · %s", hidden || spot.clipped ? "≥" : "~", spot.height, d);
        }
    }

    /** A tracked shadow in map coordinates (x right, y ahead), with velocity and when it crosses the path. */
    static final class Arrow {
        final double x, y, vx, vy, cross; final boolean hidden;
        Arrow(double x, double y, double vx, double vy, boolean hidden, double cross) {
            this.x = x; this.y = y; this.vx = vx; this.vy = vy; this.hidden = hidden; this.cross = cross;
        }
    }

    private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
    private List<Mark> marks = new ArrayList<>();
    private List<Arrow> arrows = new ArrayList<>();
    private String caption = "";
    private double halfFov = 27;
    private final float dp;

    public GroundMap(Context c) { super(c); dp = c.getResources().getDisplayMetrics().density; }

    void show(List<Mark> marks, String caption, double fx) { show(marks, new ArrayList<>(), caption, fx); }

    void show(List<Mark> marks, List<Arrow> arrows, String caption, double fx) {
        this.marks = marks; this.arrows = arrows; this.caption = caption; halfFov = Math.toDegrees(Math.atan(.5 / fx));
        StringBuilder said = new StringBuilder("Top-down map. ").append(caption);
        for (Mark m : marks) said.append(". Shadow ").append(m.name).append(", ").append(m.describe());
        setContentDescription(said);
        invalidate();
    }

    @Override protected void onDraw(Canvas c) {
        float w = getWidth(), h = getHeight(), cx = w / 2, cy = h - 20 * dp;
        p.setStyle(Paint.Style.FILL); p.setColor(0xE617191E);
        c.drawRoundRect(0, 0, w, h, 16 * dp, 16 * dp, p);

        double far = 3;
        for (Mark m : marks) {
            for (int i = 0; i < m.spot.x.length; i++)
                far = Math.max(far, Math.min(Math.hypot(m.spot.x[i], m.spot.y[i]), 12));  // farther points fall off the map
        }
        float scale = (float) ((cy - 24 * dp) / far);

        p.setStyle(Paint.Style.STROKE); p.setStrokeWidth(dp); p.setColor(0xFF2E323A);
        float step = far <= 4 ? 1 : far <= 10 ? 2 : 5;
        p.setTextSize(9 * dp);
        c.save(); c.clipRect(0, 18 * dp, w, h);
        for (float r = step; r <= far * 1.2f; r += step) {
            p.setStyle(Paint.Style.STROKE); c.drawCircle(cx, cy, r * scale, p);
            p.setStyle(Paint.Style.FILL); p.setColor(0xFF8A8F98); c.drawText((int) r + " m", cx + 3 * dp, cy - r * scale - 2 * dp, p); p.setColor(0xFF2E323A);
        }
        p.setStyle(Paint.Style.STROKE);
        float reach = (float) (far * scale), sx = (float) (reach * Math.sin(Math.toRadians(halfFov))), sy = (float) (reach * Math.cos(Math.toRadians(halfFov)));
        c.drawLine(cx, cy, cx - sx, cy - sy, p); c.drawLine(cx, cy, cx + sx, cy - sy, p);

        for (Mark m : marks) {
            int color = m.hidden ? MainActivity.CORAL : MainActivity.BLUE;
            p.setStyle(Paint.Style.FILL); p.setColor(color); p.setAlpha(150);
            for (int i = 0; i < m.spot.x.length; i++) c.drawCircle(cx + m.spot.x[i] * scale, cy - m.spot.y[i] * scale, 1.6f * dp, p);
            p.setAlpha(255);
            float x, y;
            if (!Double.isNaN(m.spot.footX)) {  // ring where the caster stands
                x = cx + (float) m.spot.footX * scale; y = cy - (float) m.spot.footY * scale;
                p.setStyle(Paint.Style.STROKE); p.setStrokeWidth(2 * dp);
                if (m.hidden) p.setPathEffect(new DashPathEffect(new float[]{4 * dp, 3 * dp}, 0));
                c.drawCircle(x, y, 8 * dp, p); p.setPathEffect(null); p.setStrokeWidth(dp);
            } else { x = cx + m.spot.x[0] * scale; y = cy - m.spot.y[0] * scale; }
            p.setStyle(Paint.Style.FILL); p.setTextSize(12 * dp); p.setTypeface(Typeface.DEFAULT_BOLD); p.setColor(0xFFECEDEF);
            c.drawText(String.valueOf(m.name), x + 10 * dp, y + 4 * dp, p); p.setTypeface(null);
        }
        p.setStrokeWidth(2 * dp);
        for (Arrow a : arrows) {  // where each tracked shadow will be in one second
            if (Math.hypot(a.vx, a.vy) < .3) continue;
            float x0 = cx + (float) a.x * scale, y0 = cy - (float) a.y * scale;
            float x1 = x0 + (float) a.vx * scale, y1 = y0 - (float) a.vy * scale;
            p.setColor(a.hidden ? MainActivity.CORAL : 0xFFECEDEF); p.setStyle(Paint.Style.STROKE);
            c.drawLine(x0, y0, x1, y1, p);
            double ang = Math.atan2(y1 - y0, x1 - x0);
            for (double side : new double[]{-.5, .5})
                c.drawLine(x1, y1, x1 - 6 * dp * (float) Math.cos(ang + side), y1 - 6 * dp * (float) Math.sin(ang + side), p);
        }
        p.setStrokeWidth(dp);
        c.restore();

        p.setStyle(Paint.Style.FILL); p.setColor(0xFFECEDEF);
        c.drawCircle(cx, cy, 4 * dp, p);
        p.setTextSize(10 * dp); p.setColor(0xFF8A8F98);
        c.drawText(caption, 8 * dp, 13 * dp, p);
        if (!marks.isEmpty()) { p.setColor(0xFFECEDEF); c.drawText(marks.get(0).name + ": " + marks.get(0).describe(), 8 * dp, h - 6 * dp, p); }
    }
}
