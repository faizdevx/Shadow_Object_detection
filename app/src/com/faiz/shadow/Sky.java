package com.faiz.shadow;

import java.util.ArrayList;
import java.util.List;

/**
 * Sun and moon for the Sky tab: where they are, when they rise and set, golden and blue hour, the moon's phase, and
 * how long a shadow is. Plain Java so LogicTest runs it on a PC. The sun comes from Geo.sun; the moon from Paul
 * Schlyter's low-precision method (a few arcminutes) with the main perturbations and the parallax that lowers it by
 * up to 1 degree near the horizon.
 */
public final class Sky {
    public static final double SUN_RISE = -0.833, MOON_RISE = 0.125;  // refraction and disc size (moon: also parallax)

    /** {elevation, azimuth} of the moon in degrees, seen from the ground, azimuth clockwise from true north. */
    public static double[] moon(long utcMillis, double lat, double lon) {
        double[] m = moonEcliptic(utcMillis); double d2 = utcMillis / 86400000.0 - 10957.5;
        double ecl = rad(23.4393 - 3.563e-7 * (d2 + 1.5));
        double x = Math.cos(m[0]) * Math.cos(m[1]), y = Math.sin(m[0]) * Math.cos(m[1]), z = Math.sin(m[1]);
        double ye = y * Math.cos(ecl) - z * Math.sin(ecl), ze = y * Math.sin(ecl) + z * Math.cos(ecl);
        double ra = Math.atan2(ye, x), dec = Math.atan2(ze, Math.hypot(x, ye));
        double h = rad((18.697374558 + 24.06570982441908 * d2) * 15 + lon) - ra, p = rad(lat);
        double el = Math.asin(Math.sin(p) * Math.sin(dec) + Math.cos(p) * Math.cos(dec) * Math.cos(h));
        double az = Math.atan2(-Math.sin(h) * Math.cos(dec), Math.sin(dec) * Math.cos(p) - Math.cos(dec) * Math.sin(p) * Math.cos(h));
        el -= Math.asin(Math.cos(el) / m[2]);  // seen from the surface, not the earth's centre
        return new double[]{Math.toDegrees(el), (Math.toDegrees(az) + 360) % 360};
    }

    /** Moon's ecliptic longitude and latitude (radians) and distance (earth radii). */
    static double[] moonEcliptic(long utcMillis) {
        double d = utcMillis / 86400000.0 - 10957.5 + 1.5;  // Schlyter's day 0 is 1999-12-31 0:00 UT
        double n = rad(125.1228 - 0.0529538083 * d), i = rad(5.1454), w = rad(318.0634 + 0.1643573223 * d);
        double a = 60.2666, e = 0.0549, mm = rad(115.3654 + 13.0649929509 * d);
        double ms = rad(356.0470 + 0.9856002585 * d), ls = ms + rad(282.9404 + 4.70935e-5 * d);
        double ea = mm + e * Math.sin(mm) * (1 + e * Math.cos(mm));
        for (int k = 0; k < 5; k++) ea -= (ea - e * Math.sin(ea) - mm) / (1 - e * Math.cos(ea));
        double xv = a * (Math.cos(ea) - e), yv = a * Math.sqrt(1 - e * e) * Math.sin(ea), v = Math.atan2(yv, xv), r = Math.hypot(xv, yv);
        double xh = r * (Math.cos(n) * Math.cos(v + w) - Math.sin(n) * Math.sin(v + w) * Math.cos(i));
        double yh = r * (Math.sin(n) * Math.cos(v + w) + Math.cos(n) * Math.sin(v + w) * Math.cos(i));
        double zh = r * Math.sin(v + w) * Math.sin(i);
        double lon = Math.atan2(yh, xh), lat = Math.atan2(zh, Math.hypot(xh, yh));
        double lm = n + w + mm, dd = lm - ls, f = lm - n;
        lon += rad(-1.274 * Math.sin(mm - 2 * dd) + 0.658 * Math.sin(2 * dd) - 0.186 * Math.sin(ms) - 0.059 * Math.sin(2 * mm - 2 * dd)
                - 0.057 * Math.sin(mm - 2 * dd + ms) + 0.053 * Math.sin(mm + 2 * dd) + 0.046 * Math.sin(2 * dd - ms) + 0.041 * Math.sin(mm - ms)
                - 0.035 * Math.sin(dd) - 0.031 * Math.sin(mm + ms) - 0.015 * Math.sin(2 * f - 2 * dd) + 0.011 * Math.sin(mm - 4 * dd));
        lat += rad(-0.173 * Math.sin(f - 2 * dd) - 0.055 * Math.sin(mm - f - 2 * dd) - 0.046 * Math.sin(mm + f - 2 * dd)
                + 0.033 * Math.sin(f + 2 * dd) + 0.017 * Math.sin(2 * mm + f));
        r += -0.58 * Math.cos(mm - 2 * dd) - 0.46 * Math.cos(2 * dd);
        return new double[]{lon, lat, r};
    }

    /** Sun's ecliptic longitude in radians (same formula as Geo.sun). */
    static double sunLongitude(long utcMillis) {
        double d = utcMillis / 86400000.0 - 10957.5, g = rad(357.529 + 0.98560028 * d), q = 280.459 + 0.98564736 * d;
        return rad(q + 1.915 * Math.sin(g) + 0.020 * Math.sin(2 * g));
    }

    /** Moon's age as an angle: 0 new, 90 first quarter, 180 full, 270 last quarter (degrees). */
    public static double phaseAngle(long utcMillis) {
        return (Math.toDegrees(moonEcliptic(utcMillis)[0] - sunLongitude(utcMillis)) % 360 + 360) % 360;
    }

    /** Share of the moon's face that is lit, 0 to 1. */
    public static double lit(long utcMillis) {
        double[] m = moonEcliptic(utcMillis);
        return (1 - Math.cos(m[0] - sunLongitude(utcMillis)) * Math.cos(m[1])) / 2;
    }

    static final String[] PHASES = {"New moon", "Waxing crescent", "First quarter", "Waxing gibbous", "Full moon", "Waning gibbous", "Last quarter", "Waning crescent"};

    public static String phaseName(long utcMillis) { return PHASES[(int) Math.floor((phaseAngle(utcMillis) + 22.5) / 45) % 8]; }

    /** Next time after from that the phase angle passes target (0 new, 180 full), to the minute. */
    public static long nextPhase(long from, double target) {
        double prev = diff(phaseAngle(from), target); long t = from;
        for (int h = 1; h <= 31 * 24; h++) {
            long u = from + h * 3600000L; double cur = diff(phaseAngle(u), target);
            if (prev < 0 && cur >= 0) { t = u - Math.round(3600000 * cur / (cur - prev)); break; }
            prev = cur;
        }
        return t;
    }

    static double diff(double a, double b) { return ((a - b) % 360 + 540) % 360 - 180; }

    /** Elevation every minute from dayStart for 24 h (1441 values). */
    public static double[] track(long dayStart, double lat, double lon, boolean moon) {
        double[] el = new double[1441];
        for (int m = 0; m <= 1440; m++) { long t = dayStart + m * 60000L; el[m] = (moon ? moon(t, lat, lon) : Geo.sun(t, lat, lon))[0]; }
        return el;
    }

    /** One crossing of an elevation: when, and whether the body was climbing. */
    public static final class Cross { public long t; public boolean up; }

    /** Every time in the track the body passes this elevation. */
    public static List<Cross> crossings(double[] track, long dayStart, double level) {
        List<Cross> out = new ArrayList<>();
        for (int m = 1; m < track.length; m++) {
            double a = track[m - 1] - level, b = track[m] - level;
            if ((a < 0) != (b < 0)) { Cross c = new Cross(); c.up = b > a; c.t = dayStart + Math.round(60000 * (m - 1 + a / (a - b))); out.add(c); }
        }
        return out;
    }

    /** First crossing in the given direction, or 0. */
    public static long first(List<Cross> cs, boolean up) { for (Cross c : cs) if (c.up == up) return c.t; return 0; }

    /** Minute of the day the track is highest. */
    public static int peak(double[] track) { int k = 0; for (int m = 1; m < track.length; m++) if (track[m] > track[k]) k = m; return k; }

    /** Shadow length of an object this tall with the sun this high, or infinity at or below the horizon. */
    public static double shadow(double height, double elevation) {
        return elevation <= 0 ? Double.POSITIVE_INFINITY : height / Math.tan(rad(elevation));
    }

    /** Height of an object from its shadow length. */
    public static double height(double shadow, double elevation) { return elevation <= 0 ? Double.NaN : shadow * Math.tan(rad(elevation)); }

    static double rad(double d) { return Math.toRadians(d); }
}
