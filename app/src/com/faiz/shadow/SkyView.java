package com.faiz.shadow;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.DashPathEffect;
import android.graphics.Paint;
import android.graphics.Path;
import android.view.View;

import java.text.SimpleDateFormat;
import java.util.Locale;

/**
 * The sun's and moon's paths for one day. Camera: drawn over the camera view where they are in the sky, from the
 * phone's rotation sensor. Dial: seen from above, north up, centre straight overhead, rim the horizon.
 */
public class SkyView extends View {
    static final int SUN = 0xFFFFC857, MOON = 0xFFB8C4FF, TEXT = 0xFFECEDEF, DIM = 0xFF8A8F98;
    static final int STEP = 5;  // minutes between path points

    public boolean dial;
    public float[] rotation;         // device to east-north-up (magnetic), null until the sensor speaks
    public double declination;       // true north minus magnetic north, degrees
    public double fx = 1.0, fy = .75;  // focal length as a share of view width and height
    public long dayStart, now;       // local midnight and the chosen time, UTC ms
    double[][] sun, moon;            // {elevation, azimuth} every STEP minutes, or null without a place
    double[] sunNow, moonNow;
    final Paint line = new Paint(Paint.ANTI_ALIAS_FLAG), fill = new Paint(Paint.ANTI_ALIAS_FLAG), text = new Paint(Paint.ANTI_ALIAS_FLAG);
    final float d = getResources().getDisplayMetrics().density;
    final SimpleDateFormat hour = new SimpleDateFormat("H", Locale.US);

    public SkyView(Context c) {
        super(c);
        line.setStyle(Paint.Style.STROKE); line.setStrokeCap(Paint.Cap.ROUND); text.setTextSize(12 * d); text.setColor(TEXT);
    }

    /** New day or place. lat NaN clears the paths. */
    public void setDay(long dayStart, double lat, double lon) {
        this.dayStart = dayStart;
        if (Double.isNaN(lat)) { sun = moon = null; invalidate(); return; }
        int n = 1440 / STEP + 1; sun = new double[n][]; moon = new double[n][];
        for (int i = 0; i < n; i++) { long t = dayStart + i * STEP * 60000L; sun[i] = Geo.sun(t, lat, lon); moon[i] = Sky.moon(t, lat, lon); }
        invalidate();
    }

    public void setNow(long now, double[] sunNow, double[] moonNow) { this.now = now; this.sunNow = sunNow; this.moonNow = moonNow; invalidate(); }

    @Override protected void onDraw(Canvas c) {
        if (sun == null) { say(c, "Needs a place: turn on location or type one below."); return; }
        if (dial) drawDial(c);
        else if (rotation == null) say(c, "Waiting for the compass…");
        else drawCamera(c);
    }

    void say(Canvas c, String s) { text.setColor(DIM); text.setTextAlign(Paint.Align.CENTER); c.drawText(s, getWidth() / 2f, getHeight() / 2f, text); text.setTextAlign(Paint.Align.LEFT); }

    // ---------- camera ----------
    /** Screen point for a sky direction, or null behind the camera. With edge true, also {right, down} off-screen. */
    float[] project(double el, double az, boolean edge) {
        float[] r = rotation; double a = Math.toRadians(az - declination), e = Math.toRadians(el);
        double wx = Math.sin(a) * Math.cos(e), wy = Math.cos(a) * Math.cos(e), wz = Math.sin(e);
        double dx = r[0] * wx + r[3] * wy + r[6] * wz, dy = r[1] * wx + r[4] * wy + r[7] * wz, dz = r[2] * wx + r[5] * wy + r[8] * wz;
        double fwd = -dz, right = dx, down = -dy;  // the back camera looks out of the phone's back
        if (fwd < .05) return edge ? new float[]{(float) right, (float) down, Float.NaN} : null;
        return new float[]{(float) (getWidth() / 2 + fx * getWidth() * right / fwd), (float) (getHeight() / 2 + fy * getHeight() * down / fwd), 0};
    }

    void drawCamera(Canvas c) {
        line.setPathEffect(null); line.setStrokeWidth(1.5f * d); line.setColor(0x99FFFFFF);
        Path p = new Path(); float[] last = null;  // horizon
        for (int az = 0; az <= 360; az += 2) last = add(p, project(0, az, false), last);
        c.drawPath(p, line);
        text.setColor(TEXT); text.setTextAlign(Paint.Align.CENTER);
        String[] names = {"N", "NE", "E", "SE", "S", "SW", "W", "NW"};
        for (int i = 0; i < 8; i++) { float[] q = project(2, i * 45, false); if (on(q)) c.drawText(names[i], q[0], q[1], text); }
        path(c, sun, SUN, true); path(c, moon, MOON, false);
        body(c, sunNow, SUN, "Sun", 13); body(c, moonNow, MOON, "Moon", 10);
        text.setTextAlign(Paint.Align.LEFT);
    }

    float[] add(Path p, float[] q, float[] last) {
        if (q == null || Math.abs(q[0] - getWidth() / 2f) > 4 * getWidth() || Math.abs(q[1] - getHeight() / 2f) > 4 * getHeight()) return null;
        if (last == null) p.moveTo(q[0], q[1]); else p.lineTo(q[0], q[1]);
        return q;
    }

    boolean on(float[] q) { return q != null && q[0] > 0 && q[1] > 0 && q[0] < getWidth() && q[1] < getHeight(); }

    /** A day's path: solid above the horizon, faint below, with the hour on it. */
    void path(Canvas c, double[][] track, int color, boolean hours) {
        line.setStrokeWidth(3 * d); line.setPathEffect(null);
        for (int above = 0; above < 2; above++) {
            Path p = new Path(); float[] last = null;
            for (double[] s : track) last = (s[0] >= 0) == (above == 1) ? add(p, project(s[0], s[1], false), last) : null;
            line.setColor(above == 1 ? color : (color & 0x00FFFFFF) | 0x40000000); c.drawPath(p, line);
        }
        if (!hours) return;
        fill.setColor(color); text.setColor(color);
        for (int i = 0; i < track.length; i += 60 / STEP) {
            if (track[i][0] < -5) continue;
            float[] q = project(track[i][0], track[i][1], false);
            if (!on(q)) continue;
            c.drawCircle(q[0], q[1], 4 * d, fill);
            c.drawText(hour.format(dayStart + i * STEP * 60000L), q[0], q[1] - 9 * d, text);
        }
    }

    /** The sun or moon at the chosen time, or an arrow at the edge pointing the way to turn. */
    void body(Canvas c, double[] at, int color, String name, float radius) {
        if (at == null) return;
        float[] q = project(at[0], at[1], true); fill.setColor(color); text.setColor(color);
        if (!Float.isNaN(q[2]) && on(q)) { c.drawCircle(q[0], q[1], radius * d, fill); c.drawText(name, q[0], q[1] + (radius + 14) * d, text); return; }
        double vx = Float.isNaN(q[2]) ? q[0] : q[0] - getWidth() / 2f, vy = Float.isNaN(q[2]) ? q[1] : q[1] - getHeight() / 2f, l = Math.hypot(vx, vy);
        if (l < 1e-6) return;
        vx /= l; vy /= l;
        double k = Math.min((getWidth() / 2f - 28 * d) / Math.max(Math.abs(vx), 1e-6), (getHeight() / 2f - 28 * d) / Math.max(Math.abs(vy), 1e-6));
        float x = (float) (getWidth() / 2f + vx * k), y = (float) (getHeight() / 2f + vy * k);
        Path a = new Path(); float s = 10 * d;
        a.moveTo((float) (x + vx * s), (float) (y + vy * s));
        a.lineTo((float) (x - vx * s - vy * s * .7), (float) (y - vy * s + vx * s * .7));
        a.lineTo((float) (x - vx * s + vy * s * .7), (float) (y - vy * s - vx * s * .7)); a.close();
        c.drawPath(a, fill);
        c.drawText(name + (at[0] < 0 ? " (below horizon)" : ""), x, (float) (y - vy * 22 * d + (vy < 0 ? 12 * d : 0)), text);
    }

    // ---------- dial ----------
    void drawDial(Canvas c) {
        float cx = getWidth() / 2f, cy = getHeight() / 2f, rad = Math.min(cx, cy) - 26 * d;
        line.setStrokeWidth(1 * d); line.setColor(0x33FFFFFF);
        line.setPathEffect(new DashPathEffect(new float[]{4 * d, 4 * d}, 0));
        for (int el = 30; el < 90; el += 30) c.drawCircle(cx, cy, rad * (90 - el) / 90f, line);
        line.setPathEffect(null); line.setColor(0x66FFFFFF); c.drawCircle(cx, cy, rad, line);
        text.setColor(DIM); text.setTextAlign(Paint.Align.CENTER);
        String[] names = {"N", "E", "S", "W"};
        for (int i = 0; i < 4; i++) { float[] q = polar(cx, cy, rad + 14 * d, i * 90); c.drawText(names[i], q[0], q[1] + 4 * d, text); }
        dialLines(c, cx, cy, rad, moon, MOON); dialLines(c, cx, cy, rad, sun, SUN);
        dialPath(c, cx, cy, rad, moon, MOON); dialPath(c, cx, cy, rad, sun, SUN);
        if (sunNow != null && sunNow[0] > 0) {  // shadow of a 1 m post at the centre: the rim is 3 m
            float[] q = polar(cx, cy, (float) (rad * Math.min(Sky.shadow(1, sunNow[0]) / 3, 1)), sunNow[1] + 180);
            line.setColor(TEXT); line.setStrokeWidth(4 * d); c.drawLine(cx, cy, q[0], q[1], line);
            text.setColor(TEXT); c.drawText("shadow", q[0], q[1] + 14 * d, text);
        }
        dot(c, cx, cy, rad, moonNow, MOON, 7); dot(c, cx, cy, rad, sunNow, SUN, 10);
        if (rotation != null) {  // which way the phone points
            float[] q = polar(cx, cy, rad, Geo.headingFromRotation(rotation) + declination); fill.setColor(TEXT);
            c.drawCircle(q[0], q[1], 4 * d, fill);
        }
        text.setTextAlign(Paint.Align.LEFT);
    }

    float[] polar(float cx, float cy, float r, double az) {
        double a = Math.toRadians(az); return new float[]{(float) (cx + r * Math.sin(a)), (float) (cy - r * Math.cos(a))};
    }

    float r(float rad, double el) { return (float) (rad * (90 - Math.max(el, 0)) / 90); }

    void dialPath(Canvas c, float cx, float cy, float rad, double[][] track, int color) {
        Path p = new Path(); boolean in = false;
        for (double[] s : track) {
            if (s[0] < 0) { in = false; continue; }
            float[] q = polar(cx, cy, r(rad, s[0]), s[1]);
            if (in) p.lineTo(q[0], q[1]); else p.moveTo(q[0], q[1]); in = true;
        }
        line.setColor(color); line.setStrokeWidth(3 * d); c.drawPath(p, line);
    }

    /** Lines from the centre to where the body rises and sets. */
    void dialLines(Canvas c, float cx, float cy, float rad, double[][] track, int color) {
        line.setColor((color & 0x00FFFFFF) | 0x66000000); line.setStrokeWidth(1.5f * d);
        for (int i = 1; i < track.length; i++)
            if ((track[i - 1][0] < 0) != (track[i][0] < 0)) { float[] q = polar(cx, cy, rad, track[i][1]); c.drawLine(cx, cy, q[0], q[1], line); }
    }

    void dot(Canvas c, float cx, float cy, float rad, double[] at, int color, float size) {
        if (at == null || at[0] < 0) return;
        float[] q = polar(cx, cy, r(rad, at[0]), at[1]); fill.setColor(color); c.drawCircle(q[0], q[1], size * d, fill);
    }
}
