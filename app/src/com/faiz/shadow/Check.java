package com.faiz.shadow;

import java.util.ArrayList;
import java.util.List;

/**
 * Photo checks from shadows. Plain Java so LogicTest and tools/CheckBench.java run it on a PC.
 *
 * One sun: the line from a shadow's tip through the point of the object that casts it passes through the sun, or
 * through where the sun would appear in the photo, even when that is off the picture. With one sun all such lines meet
 * at one spot (Kee, O'Brien and Farid, 2013). The person taps both points, because the 64 x 64 shadow map is too rough:
 * judged automatically from it, edited photos were flagged no more often than real ones (README).
 * Time: a person's shadow length gives the sun's height, and the sun's height gives the times of day it is reached.
 */
public final class Check {
    public static double tap = .02;            // assumed tap error, share of the photo's long side (tools/CheckBench.java)
    public static final double PERSON_M = 1.7;
    public static final int DISAGREE = -2;     // lines disagree, but no single one is to blame

    /** One tapped pair: shadow tip and object point, in image pixels. */
    public static final class Axis {
        public double x1, y1, x2, y2, error;   // tip and object point scaled to the image; miss in tap errors
    }

    public static final class Result {
        public final List<Axis> axes = new ArrayList<>();
        public double[] spot;                  // shared spot in homogeneous scaled coordinates, null under 3 lines
        public int odd = -1;                   // index of the line that disagrees, -1 if all agree, DISAGREE if unclear
        public boolean agree() { return spot != null && odd == -1; }
    }

    /** pairs: {tipX, tipY, objX, objY} in pixels of a w x h image. */
    public static Result oneSun(List<double[]> pairs, double w, double h) {
        Result r = new Result(); double s = Math.max(w, h) / 2;
        for (double[] p : pairs) {
            if (Math.hypot(p[2] - p[0], p[3] - p[1]) < 1e-9) continue;
            Axis a = new Axis(); a.x1 = (p[0] - w / 2) / s; a.y1 = (p[1] - h / 2) / s; a.x2 = (p[2] - w / 2) / s; a.y2 = (p[3] - h / 2) / s;
            r.axes.add(a);
        }
        int n = r.axes.size();
        if (n < 3) return r;  // two lines always meet somewhere
        r.spot = spot(r.axes, -1);
        for (Axis a : r.axes) a.error = z(a, r.spot);
        if (fits(r.axes, r.spot)) return r;
        r.odd = DISAGREE;
        if (n < 4) return r;  // dropping one of three leaves two, which always meet: no way to say which is wrong
        double best = 1e9;
        for (int i = 0; i < n; i++) {  // the line whose removal lets all the others meet
            List<Axis> others = new ArrayList<>(r.axes); others.remove(i);
            double[] v = spot(others, -1); double c = chi2(others, v);
            if (fits(others, v) && c < best) { best = c; r.odd = i; }
        }
        return r;
    }

    /** 99% points of chi-squared for 1..10 degrees of freedom. */
    static final double[] CHI99 = {6.63, 9.21, 11.34, 13.28, 15.09, 16.81, 18.48, 20.09, 21.67, 23.21};

    static boolean fits(List<Axis> axes, double[] v) {
        int df = axes.size() - 2;
        return chi2(axes, v) <= (df <= CHI99.length ? CHI99[df - 1] : df + 2.33 * Math.sqrt(2 * df));
    }

    static double chi2(List<Axis> axes, double[] v) { double c = 0; for (Axis a : axes) { double q = z(a, v); c += q * q; } return c; }

    static double[] line(Axis a) { return new double[]{a.y1 - a.y2, a.x2 - a.x1, a.x1 * a.y2 - a.x2 * a.y1}; }

    /**
     * The spot that best fits all lines but skip, each line weighted by how far its taps are from the spot (a line
     * pins down points near its taps better than points far away). Reweighted least squares, smallest eigenvector.
     */
    static double[] spot(List<Axis> axes, int skip) {
        double[] v = null;
        for (int it = 0; it < 10; it++) {
            double[][] m = new double[3][3];
            for (int i = 0; i < axes.size(); i++) {
                if (i == skip) continue;
                double[] l = line(axes.get(i)); double w = v == null ? 1 / (l[0] * l[0] + l[1] * l[1]) : 1 / spread(axes.get(i), v);
                for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) m[r][c] += w * l[r] * l[c];
            }
            v = smallest(m);
        }
        return v;
    }

    /** |q1|^2 + |q2|^2: how much tap error at the two points moves the line where it passes the spot (homogeneous). */
    static double spread(Axis a, double[] v) {
        double q1x = a.x1 * v[2] - v[0], q1y = a.y1 * v[2] - v[1], q2x = a.x2 * v[2] - v[0], q2y = a.y2 * v[2] - v[1];
        return Math.max(q1x * q1x + q1y * q1y + q2x * q2x + q2y * q2y, 1e-24);
    }

    /** How many tap errors (TAP) the line misses the spot by. Same at any distance, including a spot at infinity. */
    static double z(Axis a, double[] v) {
        double[] l = line(a);
        return Math.abs(l[0] * v[0] + l[1] * v[1] + l[2] * v[2]) / (tap * 2 * Math.sqrt(spread(a, v)));  // scaled units are half the long side
    }

    /** Eigenvector of the smallest eigenvalue of a symmetric 3 x 3 matrix (Jacobi rotations). */
    static double[] smallest(double[][] a) {
        double[][] v = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        for (int sweep = 0; sweep < 50; sweep++) {
            int p = 0, q = 1;
            for (int i = 0; i < 3; i++) for (int j = i + 1; j < 3; j++) if (Math.abs(a[i][j]) > Math.abs(a[p][q])) { p = i; q = j; }
            if (Math.abs(a[p][q]) < 1e-15) break;
            double t = .5 * Math.atan2(2 * a[p][q], a[q][q] - a[p][p]), c = Math.cos(t), s = Math.sin(t);
            for (int k = 0; k < 3; k++) {  // a = a R, then R^T a, v = v R
                double akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
            }
            for (int k = 0; k < 3; k++) {
                double apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
            }
            for (int k = 0; k < 3; k++) {
                double vkp = v[k][p], vkq = v[k][q]; v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq;
            }
        }
        int k = 0;
        for (int i = 1; i < 3; i++) if (a[i][i] < a[k][k]) k = i;
        return new double[]{v[0][k], v[1][k], v[2][k]};
    }

    /** Length of a shadow on the ground in metres, along its own long axis. */
    public static double length(Geo.Spot s) {
        int n = s.x.length; double xx = 0, yy = 0, xy = 0;
        for (int i = 0; i < n; i++) { double x = s.x[i] - s.cx, y = s.y[i] - s.cy; xx += x * x; yy += y * y; xy += x * y; }
        double ang = .5 * Math.atan2(2 * xy, xx - yy), ax = Math.cos(ang), ay = Math.sin(ang), lo = 1e9, hi = -1e9;
        for (int i = 0; i < n; i++) { double t = s.x[i] * ax + s.y[i] * ay; lo = Math.min(lo, t); hi = Math.max(hi, t); }
        return hi - lo;
    }

    /** Sun height in degrees from a caster's height and its shadow's length on flat ground. */
    public static double elevation(double casterM, double shadowM) { return Math.toDegrees(Math.atan2(casterM, shadowM)); }

    /**
     * Times (UTC ms) within the 24 h from dayStart when the sun stands at this height: usually one in the morning and
     * one in the afternoon, none if it never gets that high. Found minute by minute.
     */
    public static List<Long> times(long dayStart, double lat, double lon, double elevation) {
        List<Long> out = new ArrayList<>();
        double prev = Geo.sun(dayStart, lat, lon)[0] - elevation;
        for (int m = 1; m <= 1440; m++) {
            long t = dayStart + m * 60000L; double cur = Geo.sun(t, lat, lon)[0] - elevation;
            if ((prev < 0) != (cur < 0)) out.add(t - Math.round(60000 * cur / (cur - prev)));
            prev = cur;
        }
        return out;
    }
}
