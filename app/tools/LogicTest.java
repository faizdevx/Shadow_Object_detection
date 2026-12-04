import com.faiz.shadow.Check;
import com.faiz.shadow.Geo;
import com.faiz.shadow.ShadowLogic;
import com.faiz.shadow.Sky;
import com.faiz.shadow.Tracker;
import java.util.List;

/** Synthetic checks for ShadowLogic. Run by build.ps1 before packaging. */
public class LogicTest {
    static final int N = ShadowLogic.N;

    /** A cast-shadow rectangle; caster = a caster object above it, orphan = the model says its caster is out of frame. */
    static float[] maps(int x0, int y0, int w, int h, boolean caster, boolean orphan) {
        float[] p = new float[4 * N * N];
        for (int y = y0; y < y0 + h; y++) for (int x = x0; x < x0 + w; x++) {
            p[y * N + x] = .9f; p[N * N + y * N + x] = .9f; p[3 * N * N + y * N + x] = orphan ? .9f : .05f;
        }
        if (caster) for (int y = y0 - 10; y < y0; y++) for (int x = x0; x < x0 + w; x++) p[2 * N * N + y * N + x] = .9f;
        return p;
    }

    static void check(boolean ok, String what) { if (!ok) throw new AssertionError(what); }

    public static void main(String[] a) {
        // Photo: hidden score follows the model's caster-out-of-frame channel
        List<ShadowLogic.Blob> seen = ShadowLogic.analyse(maps(20, 30, 6, 20, true, false), null, null);
        List<ShadowLogic.Blob> alone = ShadowLogic.analyse(maps(20, 30, 6, 20, false, true), null, null);
        check(seen.size() == 1 && seen.get(0).hidden < .2f, "visible caster should clear the shadow");
        check(alone.size() == 1 && alone.get(0).hidden > .7f, "lone cast shadow should look hidden");

        // Live: only the shadow changes -> hidden mover; the whole frame changes (camera shake) -> no alert
        int[] prev = new int[N * N], cur = new int[N * N], shake = new int[N * N];
        for (int i = 0; i < N * N; i++) { prev[i] = 120; cur[i] = 120; shake[i] = i % 2 == 0 ? 160 : 80; }
        for (int y = 30; y < 50; y++) for (int x = 20; x < 26; x++) cur[y * N + x] = 60;
        float[] p = maps(20, 30, 6, 20, false, false);
        check(ShadowLogic.analyse(p, cur, prev).get(0).hiddenMover(), "moving lone shadow should alert");
        check(ShadowLogic.analyse(p, cur, prev).get(0).hidden > .7f, "hidden mover should be drawn as hidden");
        check(!ShadowLogic.analyse(p, shake, prev).get(0).hiddenMover(), "camera shake should not alert");
        check(!ShadowLogic.analyse(p, prev, prev).get(0).hiddenMover(), "still shadow should not alert");

        // The parked-car case: a still caster-like object sits beside the moving shadow -> still alert
        float[] car = maps(20, 30, 6, 20, true, false);
        check(ShadowLogic.analyse(car, cur, prev).get(0).hiddenMover(), "moving shadow beside a still car should alert");
        check(!ShadowLogic.analyse(car, prev, prev).get(0).hiddenMover(), "still shadow beside a car should not alert");
        // A visible walker: pixels right above the shadow change with it -> no alert
        int[] walk = cur.clone();
        for (int y = 24; y < 30; y++) for (int x = 18; x < 28; x++) walk[y * N + x] = 200;
        check(!ShadowLogic.analyse(p, walk, prev).get(0).hiddenMover(), "visible walker should not alert");

        // Tiny specks are ignored
        check(ShadowLogic.analyse(maps(5, 5, 2, 2, false, true), null, null).isEmpty(), "speck should be ignored");

        ShadowLogic.Debounce d = new ShadowLogic.Debounce();
        check(!d.push(true) && !d.push(false) && d.push(true) == false && d.push(true), "debounce 3 of 5");
        geometry();
        quiet();
        tracking();
        sunChecks();
        sky();
        System.out.println("logic tests passed");
    }


    /** Sky tab: published sunrise, sunset and moon phases. Moon position also matched PyEphem within 0.1 degree. */
    static void sky() {
        long day = 1718928000000L;  // 21 Jun 2024 0:00 UTC, London: sunrise 03:43, sunset 20:21 UTC
        List<Sky.Cross> rs = Sky.crossings(Sky.track(day, 51.5074, -0.1278, false), day, Sky.SUN_RISE);
        check(Math.abs(Sky.first(rs, true) - (day + (3 * 60 + 43) * 60000L)) < 3 * 60000, "London midsummer sunrise");
        check(Math.abs(Sky.first(rs, false) - (day + (20 * 60 + 21) * 60000L)) < 3 * 60000, "London midsummer sunset");
        long jan = 1704067200000L;  // 1 Jan 2024: new moon 11 Jan 11:57, full moon 25 Jan 17:54 UTC
        check(Math.abs(Sky.nextPhase(jan, 0) - 1704974220000L) < 3 * 3600000L, "new moon 11 Jan 2024, got " + Sky.nextPhase(jan, 0));
        check(Math.abs(Sky.nextPhase(jan, 180) - 1706205240000L) < 3 * 3600000L, "full moon 25 Jan 2024, got " + Sky.nextPhase(jan, 180));
        check(Sky.phaseName(1706205240000L).equals("Full moon") && Sky.lit(1706205240000L) > .99, "full moon is named and lit");
        check(Math.abs(Sky.shadow(1, 45) - 1) < 1e-9 && Math.abs(Sky.height(1, 45) - 1) < 1e-9 && Sky.shadow(1, -2) == Double.POSITIVE_INFINITY, "shadow length");
    }

    /** A 1.7 m caster's shadow, drawn through a camera with an independent projection, must come back in metres. */
    static void geometry() {
        // sun over Lucknow: solar noon in December and June, and sunrise side at the March equinox
        double[] dec = Geo.sun(java.time.Instant.parse("2026-12-21T06:34:00Z").toEpochMilli(), 26.85, 80.95);
        check(Math.abs(dec[0] - 39.7) < 1 && Math.abs(dec[1] - 180) < 3, "December noon sun: " + dec[0] + " " + dec[1]);
        double[] jun = Geo.sun(java.time.Instant.parse("2026-06-21T06:38:00Z").toEpochMilli(), 26.85, 80.95);
        check(Math.abs(jun[0] - 86.6) < 1, "June noon sun: " + jun[0]);
        double[] morn = Geo.sun(java.time.Instant.parse("2026-03-20T01:30:00Z").toEpochMilli(), 26.85, 80.95);
        check(morn[0] > 5 && morn[0] < 25 && morn[1] > 85 && morn[1] < 110, "equinox morning sun is in the east: " + morn[1]);

        double camH = 1.4, tilt = Math.toRadians(20), fx = 1.0, fy = 0.75;
        double footX = -0.6, footY = 3.0, sunEl = 40, dir = 60, length = 1.7 / Math.tan(Math.toRadians(sunEl));
        double ax = Math.sin(Math.toRadians(dir)), ay = Math.cos(Math.toRadians(dir));
        boolean[] cells = new boolean[N * N];
        for (double a = 0; a <= length; a += .01)
            for (double w = -.12; w <= .12; w += .01) {
                double x = footX + a * ax + w * ay, y = footY + a * ay - w * ax;
                double zc = y * Math.cos(tilt) + camH * Math.sin(tilt), yc = -y * Math.sin(tilt) + camH * Math.cos(tilt);
                int u = (int) ((.5 + fx * x / zc) * N), v = (int) ((.5 + fy * yc / zc) * N);
                if (u >= 0 && v >= 0 && u < N && v < N) cells[v * N + u] = true;
            }
        Geo.Spot s = Geo.locate(cells, N, fx, fy, Geo.upFromTilt(20), camH, dir, sunEl);
        check(s != null && Math.abs(s.height - 1.7) < .3, "caster height " + (s == null ? "none" : s.height));
        check(Math.hypot(s.footX - footX, s.footY - footY) < .35, "caster foot " + s.footX + " " + s.footY);
        Geo.Spot noSun = Geo.locate(cells, N, fx, fy, Geo.upFromTilt(20), camH, Double.NaN, 0);
        check(Double.isNaN(noSun.height) && noSun.distance > 2 && noSun.distance < 3.5, "no sun: distance only");
        check(Geo.locate(cells, N, fx, fy, Geo.upFromTilt(-45), camH, dir, sunEl) == null, "looking up finds no ground");

        // rotation matrix of an upright phone facing east: device x = south, y = up, z (screen) = west
        float[] r = {0, 0, -1, -1, 0, 0, 0, 1, 0};
        check(Math.abs(Geo.headingFromRotation(r) - 90) < .01, "heading east");
        double[] up = Geo.upFromRotation(r);
        check(Math.abs(up[1] + 1) < .01 && Math.abs(up[2]) < .01, "upright phone: up is image-up");
    }

    /** Hand-made frames for each reason to stay quiet, and one good frame that must not be silenced. */
    static void quiet() {
        float[] p = maps(20, 30, 10, 20, false, false);
        int[] hard = new int[N * N], soft = new int[N * N], dark = new int[N * N], glare = new int[N * N];
        for (int i = 0; i < N * N; i++) { boolean sh = p[i] > .5f; hard[i] = sh ? 60 : 200; soft[i] = sh ? 185 : 200; dark[i] = 20; glare[i] = 150; }
        for (int i = N * N / 2; i < N * N / 2 + 400; i++) glare[i] = 255;
        check(ShadowLogic.quiet(p, hard, 40) == null, "hard shadow in sun is fine");
        check(ShadowLogic.quiet(p, hard, Double.NaN) == null, "unknown sun is not a reason to stay quiet");
        int[] dusk = new int[N * N];
        for (int i = 0; i < N * N; i++) dusk[i] = p[i] > .5f ? 40 : 80;
        check("No direct sun".equals(ShadowLogic.quiet(p, dusk, 3)), "sun below 8 degrees, dim scene");
        check(ShadowLogic.quiet(p, hard, 3) == null, "after sunset but brightly lit: a lamp, keep working");
        check("Too dark".equals(ShadowLogic.quiet(p, dark, Double.NaN)), "night frame");
        check("Glare on the ground".equals(ShadowLogic.quiet(p, glare, 40)), "glare");
        check("Light too soft for clear shadows".equals(ShadowLogic.quiet(p, soft, 40)), "cloudy: shadow barely darker");
    }

    /** Lines through one spot agree; a turned one is named. The time check finds the hour it was made from. */
    static void sunChecks() {
        double sx = 400, sy = -900;  // the sun's spot, above a 1000 x 750 photo
        double[][] tips = {{100, 600}, {300, 700}, {650, 650}, {900, 500}, {500, 400}};
        java.util.List<double[]> real = new java.util.ArrayList<>(), fake = new java.util.ArrayList<>();
        for (int i = 0; i < tips.length; i++) {
            double x = tips[i][0], y = tips[i][1], t = .3;  // object point a third of the way toward the sun
            real.add(new double[]{x, y, x + t * (sx - x), y + t * (sy - y)});
            double a = Math.atan2(sy - y, sx - x) + (i == 2 ? Math.toRadians(60) : 0), l = Math.hypot(sx - x, sy - y) * t;
            fake.add(new double[]{x, y, x + l * Math.cos(a), y + l * Math.sin(a)});
        }
        check(Check.oneSun(real, 1000, 750).agree(), "lines through one spot agree");
        check(Check.oneSun(fake, 1000, 750).odd == 2, "turned line is named, got " + Check.oneSun(fake, 1000, 750).odd);
        check(Check.oneSun(fake.subList(0, 3), 1000, 750).odd == Check.DISAGREE, "three lines: disagree, nobody named");
        check(Check.oneSun(real.subList(0, 2), 1000, 750).spot == null, "two lines are not enough to judge");

        // Lucknow, 3 Dec: the sun at 10:30 IST, then back from that height to the time
        long day = java.time.Instant.parse("2026-12-02T18:30:00Z").toEpochMilli(), at1030 = day + (10 * 60 + 30) * 60000L;
        double el = Geo.sun(at1030, 26.85, 80.95)[0];
        java.util.List<Long> ts = Check.times(day, 26.85, 80.95, el);
        check(ts.size() == 2 && Math.abs(ts.get(0) - at1030) < 120000, "morning time found again: " + ts);
        check(Check.times(day, 26.85, 80.95, 60).isEmpty(), "a December sun never reaches 60 degrees there");
        check(Math.abs(Check.elevation(1.7, 1.7) - 45) < 1e-9, "shadow as long as the person: 45 degrees");
    }

    /** A hidden walker 10 m ahead crossing from the right at 1 m/s, seen at 10 Hz with 10 cm of jitter. */
    static void tracking() {
        Tracker tr = new Tracker(); java.util.Random rnd = new java.util.Random(1);
        java.util.List<Tracker.Track> ts = null;
        for (int f = 0; f < 20; f++) {
            double x = 6 - f * .1;  // starts 6 m to the right
            ts = tr.update(f * 100L, new double[]{x + rnd.nextGaussian() * .1, -8 + rnd.nextGaussian() * .1},
                    new double[]{10 + rnd.nextGaussian() * .1, 4}, new boolean[]{true, false});
        }
        Tracker.Track walker = ts.stream().filter(t -> t.hidden).findFirst().get(), still = ts.stream().filter(t -> !t.hidden).findFirst().get();
        check(ts.size() == 2 && walker.confirmed(), "two tracks, kept apart");
        check(Math.abs(walker.vx + 1) < .25 && Math.abs(walker.vy) < .25, "walker velocity " + walker.vx + " " + walker.vy);
        double t = Tracker.crossTime(walker, 0, 0, 0, 1);  // observer at origin facing +y, 1 m either side
        check(Math.abs(t - (4.1 - 1) / 1.0) < .6, "crosses the path in about 3 s, got " + t);
        check(Double.isNaN(Tracker.crossTime(still, 0, 0, 0, 1)), "a still shadow never crosses");
        check(Double.isNaN(Tracker.crossTime(walker, 0, 0, Math.PI, 1)), "facing away: it crosses behind");
        ts = tr.update(3200, new double[0], new double[0], new boolean[0]);
        check(ts.isEmpty(), "tracks forgotten after 1.2 s unseen");
    }
}
