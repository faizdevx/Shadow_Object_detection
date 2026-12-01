package com.faiz.shadow;

import java.util.ArrayList;
import java.util.List;

/**
 * Follows shadows on the ground from frame to frame and says when a hidden one will cross your path.
 * Works in a fixed world frame (metres, x east / y north on the phone, the city frame in the benchmark), so turning
 * the camera does not look like the shadow moving. Plain Java so LogicTest and tools/Replay.java run it too.
 * Position and velocity are a straight-line fit over the last WINDOW_MS of matches: shadow positions jitter by about
 * as much as a walker moves in one frame, and a fit over many frames averages that out.
 */
public final class Tracker {
    static final double GATE = 1.5;        // metres a shadow may jump between frames, plus what its speed explains
    static final long FORGET_MS = 1200;    // a track not seen for this long is dropped
    static final long WINDOW_MS = 1500;    // history used for the fit
    static final double MAX_SPEED = 15;    // m/s; faster is a mismatch, not a mover

    public static final class Track {
        public int id, hits;
        public double x, y, vx, vy;         // fitted position at the last update, and velocity
        public long seenMs;                 // last time a shadow matched
        public boolean hidden;              // the latest matching shadow was a hidden mover
        final List<double[]> history = new ArrayList<>();  // {t seconds, x, y}
        public boolean confirmed() { return hits >= 3; }
        public double speed() { return Math.hypot(vx, vy); }

        void fit(double now) {
            int n = history.size();
            double mt = 0, mx = 0, my = 0;
            for (double[] h : history) { mt += h[0]; mx += h[1]; my += h[2]; }
            mt /= n; mx /= n; my /= n;
            double stt = 0, stx = 0, sty = 0;
            for (double[] h : history) { double d = h[0] - mt; stt += d * d; stx += d * (h[1] - mx); sty += d * (h[2] - my); }
            vx = stt > 1e-6 ? stx / stt : 0; vy = stt > 1e-6 ? sty / stt : 0;
            double s = speed();
            if (s > MAX_SPEED) { vx *= MAX_SPEED / s; vy *= MAX_SPEED / s; }
            x = mx + vx * (now - mt); y = my + vy * (now - mt);
        }
    }

    private final List<Track> tracks = new ArrayList<>();
    private int nextId = 1;

    /** One frame: ground positions (world frame) of the shadows seen now. Returns the live tracks. */
    public List<Track> update(long tMs, double[] xs, double[] ys, boolean[] hidden) {
        double now = tMs / 1000.0;
        boolean[] used = new boolean[tracks.size()];
        List<Track> born = new ArrayList<>();
        for (int i = 0; i < xs.length; i++) {
            int best = -1; double bestD = Double.MAX_VALUE;
            for (int j = 0; j < tracks.size(); j++) {
                if (used[j]) continue;
                Track t = tracks.get(j);
                double dt = now - t.seenMs / 1000.0;  // where the track should be by now
                double d = Math.hypot(xs[i] - (t.x + t.vx * dt), ys[i] - (t.y + t.vy * dt));
                if (d < GATE + .3 * t.speed() && d < bestD) { best = j; bestD = d; }
            }
            Track t;
            if (best < 0) { t = new Track(); t.id = nextId++; born.add(t); }
            else { used[best] = true; t = tracks.get(best); }
            t.history.add(new double[]{now, xs[i], ys[i]});
            t.history.removeIf(h -> now - h[0] > WINDOW_MS / 1000.0);
            t.hits++; t.hidden = hidden[i]; t.seenMs = tMs;
            t.fit(now);
        }
        tracks.removeIf(t -> tMs - t.seenMs > FORGET_MS);
        tracks.addAll(born);
        return new ArrayList<>(tracks);
    }

    /**
     * Seconds until the track enters the corridor straight ahead of an observer at (ox, oy) facing heading
     * (radians, clockwise from world +y), halfWidth metres either side. 0 if already in it; NaN if it is not
     * heading in, is slower than walking pace, or crosses behind the observer.
     */
    public static double crossTime(Track t, double ox, double oy, double heading, double halfWidth) {
        double s = Math.sin(heading), c = Math.cos(heading);
        double dx = t.x - ox, dy = t.y - oy;
        double fwd = dx * s + dy * c, lat = dx * c - dy * s;      // ahead / to the right of the observer
        double vf = t.vx * s + t.vy * c, vl = t.vx * c - t.vy * s;
        if (Math.abs(lat) <= halfWidth) return fwd > 0 ? 0 : Double.NaN;
        if (t.speed() < .3 || lat * vl >= 0) return Double.NaN;
        double time = (Math.abs(lat) - halfWidth) / Math.abs(vl);
        return fwd + vf * time > 0 && time < 10 ? time : Double.NaN;
    }
}
