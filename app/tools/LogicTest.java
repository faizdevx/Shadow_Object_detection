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
        List<ShadowLogic.Blob> seen = ShadowLogic.analyse(maps(20, 30, 6, 20, true, false), null, null, 1);
        List<ShadowLogic.Blob> alone = ShadowLogic.analyse(maps(20, 30, 6, 20, false, true), null, null, 1);
        check(seen.size() == 1 && seen.get(0).hidden < .2f, "visible caster should clear the shadow");
        check(alone.size() == 1 && alone.get(0).hidden > .7f, "lone cast shadow should look hidden");
        check(alone.get(0).kind[0] == max(alone.get(0).kind), "tall thin shadow should read as a person");

        // Live: only the shadow changes -> hidden mover; the whole frame changes (camera shake) -> no alert
        int[] prev = new int[N * N], cur = new int[N * N], shake = new int[N * N];
        for (int i = 0; i < N * N; i++) { prev[i] = 120; cur[i] = 120; shake[i] = i % 2 == 0 ? 160 : 80; }
        for (int y = 30; y < 50; y++) for (int x = 20; x < 26; x++) cur[y * N + x] = 60;
        float[] p = maps(20, 30, 6, 20, false, false);
        check(ShadowLogic.analyse(p, cur, prev, 1).get(0).hiddenMover(), "moving lone shadow should alert");
        check(ShadowLogic.analyse(p, cur, prev, 1).get(0).hidden > .7f, "hidden mover should be drawn as hidden");
        check(!ShadowLogic.analyse(p, shake, prev, 1).get(0).hiddenMover(), "camera shake should not alert");
        check(!ShadowLogic.analyse(p, prev, prev, 1).get(0).hiddenMover(), "still shadow should not alert");

        // The parked-car case: a still caster-like object sits beside the moving shadow -> still alert
        float[] car = maps(20, 30, 6, 20, true, false);
        check(ShadowLogic.analyse(car, cur, prev, 1).get(0).hiddenMover(), "moving shadow beside a still car should alert");
        check(!ShadowLogic.analyse(car, prev, prev, 1).get(0).hiddenMover(), "still shadow beside a car should not alert");
        // A visible walker: pixels right above the shadow change with it -> no alert
        int[] walk = cur.clone();
        for (int y = 24; y < 30; y++) for (int x = 18; x < 28; x++) walk[y * N + x] = 200;
        check(!ShadowLogic.analyse(p, walk, prev, 1).get(0).hiddenMover(), "visible walker should not alert");

        // Tiny specks are ignored
        check(ShadowLogic.analyse(maps(5, 5, 2, 2, false, true), null, null, 1).isEmpty(), "speck should be ignored");

        ShadowLogic.Debounce d = new ShadowLogic.Debounce();
        check(!d.push(true) && !d.push(false) && d.push(true) == false && d.push(true), "debounce 3 of 5");
        System.out.println("logic tests passed");
    }

    static float max(float[] v) { float m = v[0]; for (float x : v) m = Math.max(m, x); return m; }
}
