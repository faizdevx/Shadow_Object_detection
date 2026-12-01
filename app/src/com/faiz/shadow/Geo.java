package com.faiz.shadow;

/**
 * Pixels to metres. A pinhole camera at a known height and tilt puts each shadow cell on the ground; the sun's
 * position then gives which end the caster stands at and how tall it is. Plain Java so LogicTest runs it on a PC.
 *
 * Camera coordinates: x right, y down, z forward. Map coordinates: x metres right, y metres ahead of the camera.
 * shortcut: assumes flat ground and no lens distortion; shadows on walls or slopes come out wrong.
 */
public final class Geo {
    public static final double MIN_SUN = 8, MAX_RANGE = 40;  // lower sun or farther ground is too stretched to trust

    public static final class Spot {
        public float[] x, y;           // ground points of the shadow
        public double footX, footY;    // sun-side end of the shadow (the caster stands here or beyond); NaN without sun
        public double distance;        // metres to the foot, or to the nearest shadow point without sun
        public double cx, cy;          // centre of the shadow: what the tracker follows when there is no foot
        public double height = Double.NaN;  // caster height; NaN without sun
        public boolean clipped;        // shadow leaves the frame, so height is only a lower bound
    }

    /** {elevation, azimuth} of the sun in degrees, azimuth clockwise from true north. Accurate to about 0.1 degree. */
    public static double[] sun(long utcMillis, double lat, double lon) {
        double d = utcMillis / 86400000.0 - 10957.5;  // days since 2000-01-01 12:00 UTC
        double g = rad(357.529 + 0.98560028 * d), q = 280.459 + 0.98564736 * d;
        double l = rad(q + 1.915 * Math.sin(g) + 0.020 * Math.sin(2 * g)), e = rad(23.439 - 0.00000036 * d);
        double ra = Math.atan2(Math.cos(e) * Math.sin(l), Math.cos(l)), dec = Math.asin(Math.sin(e) * Math.sin(l));
        double h = rad((18.697374558 + 24.06570982441908 * d) * 15 + lon) - ra, p = rad(lat);
        double el = Math.asin(Math.sin(p) * Math.sin(dec) + Math.cos(p) * Math.cos(dec) * Math.cos(h));
        double az = Math.atan2(-Math.sin(h) * Math.cos(dec), Math.sin(dec) * Math.cos(p) - Math.cos(dec) * Math.sin(p) * Math.cos(h));
        return new double[]{Math.toDegrees(el), (Math.toDegrees(az) + 360) % 360};
    }

    /** "Up" in camera coordinates for a level camera tilted down by this many degrees. */
    public static double[] upFromTilt(double tiltDown) {
        return new double[]{0, -Math.cos(rad(tiltDown)), -Math.sin(rad(tiltDown))};
    }

    /** "Up" in camera coordinates from Android's rotation matrix (device to east-north-up), phone held in portrait. */
    public static double[] upFromRotation(float[] r) { return new double[]{r[6], -r[7], -r[8]}; }

    /** Compass heading of the back camera in degrees. Looking straight down, the top of the phone gives the heading. */
    public static double headingFromRotation(float[] r) {
        double east = -r[2], north = -r[5];
        if (Math.hypot(east, north) < .3) { east = r[1]; north = r[4]; }
        return (Math.toDegrees(Math.atan2(east, north)) + 360) % 360;
    }

    /**
     * cells: n x n shadow mask over the whole image. fx, fy: focal length as a share of image width and height.
     * up: unit vector away from the ground in camera coordinates. shadowDir: way shadows point on the ground,
     * degrees clockwise from straight ahead; NaN (or a sun below MIN_SUN) means no height or foot.
     * Returns null when the shadow is not on visible ground.
     */
    public static Spot locate(boolean[] cells, int n, double fx, double fy, double[] up, double camHeight,
                              double shadowDir, double sunElevation) {
        double ux = up[0], uy = up[1], uz = up[2];
        double fX = -uz * ux, fY = -uz * uy, fZ = 1 - uz * uz, len = Math.sqrt(fX * fX + fY * fY + fZ * fZ);
        if (len < 1e-3) { fX = 0; fY = -1; fZ = 0; len = 1; }  // looking straight down: image top is "ahead"
        fX /= len; fY /= len; fZ /= len;
        double rX = fY * uz - fZ * uy, rY = fZ * ux - fX * uz, rZ = fX * uy - fY * ux;
        float[] xs = new float[n * n], ys = new float[n * n];
        int count = 0; boolean clipped = false;
        for (int i = 0; i < n * n; i++) {
            if (!cells[i]) continue;
            int cx = i % n, cy = i / n;
            clipped |= cx == 0 || cy == 0 || cx == n - 1 || cy == n - 1;
            double dx = ((cx + .5) / n - .5) / fx, dy = ((cy + .5) / n - .5) / fy;
            double down = -(dx * ux + dy * uy + uz);
            if (down < .035 * Math.sqrt(dx * dx + dy * dy + 1)) continue;  // at or above the horizon
            double t = camHeight / down;
            double x = t * (dx * rX + dy * rY + rZ), y = t * (dx * fX + dy * fY + fZ);
            if (Math.hypot(x, y) > MAX_RANGE) continue;
            xs[count] = (float) x; ys[count] = (float) y; count++;
        }
        if (count < 3) return null;
        Spot s = new Spot();
        s.x = java.util.Arrays.copyOf(xs, count); s.y = java.util.Arrays.copyOf(ys, count); s.clipped = clipped;
        for (int i = 0; i < count; i++) { s.cx += xs[i] / count; s.cy += ys[i] / count; }
        s.footX = s.footY = Double.NaN;
        if (Double.isNaN(shadowDir) || !(sunElevation >= MIN_SUN)) {
            s.distance = MAX_RANGE;
            for (int i = 0; i < count; i++) s.distance = Math.min(s.distance, Math.hypot(xs[i], ys[i]));
            return s;
        }
        double ax = Math.sin(rad(shadowDir)), ay = Math.cos(rad(shadowDir)), lo = 1e9, hi = -1e9;
        for (int i = 0; i < count; i++) { double a = xs[i] * ax + ys[i] * ay; lo = Math.min(lo, a); hi = Math.max(hi, a); }
        double sumX = 0, sumY = 0; int near = 0;
        for (int i = 0; i < count; i++)
            if (xs[i] * ax + ys[i] * ay <= lo + .1 * (hi - lo)) { sumX += xs[i]; sumY += ys[i]; near++; }
        s.footX = sumX / near; s.footY = sumY / near;
        s.distance = Math.hypot(s.footX, s.footY);
        s.height = (hi - lo) * Math.tan(rad(Math.min(sunElevation, 85)));
        return s;
    }

    static double rad(double d) { return Math.toRadians(d); }
}
