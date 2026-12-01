import com.faiz.shadow.Geo;
import com.faiz.shadow.ShadowLogic;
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
        System.out.println("logic tests passed");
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
}
