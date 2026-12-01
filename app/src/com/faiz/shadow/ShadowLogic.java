package com.faiz.shadow;

import java.util.ArrayList;
import java.util.List;

/**
 * Turns the model's 64x64 maps into findings. Plain Java so tools/LogicTest.java can run it on a PC.
 * Photo: the model's own "caster out of frame" channel says whether a cast shadow's caster is cut away or covered.
 * Live: a shadow that moves while nothing around it moves points at someone hidden behind cover.
 */
public final class ShadowLogic {
    public static final int N = 64;            // model output grid
    static final float MIN_AREA = 12;          // ~0.3% of the frame; smaller blobs are noise
    static final int RING = 3;                 // cells around a blob whose motion tells a visible caster
    static final int DIFF = 14;                // grey-level change (0..255) that counts as motion

    public static final String[] KINDS = {"Person", "Vehicle", "Small object / animal", "Pole / structure"};

    public static final class Blob {
        public int id, area, minX, minY, maxX, maxY;
        public float cast;          // mean cast-shadow probability over the blob
        public float moveIn = -1;   // share of blob cells that changed since last frame (-1 = no previous frame)
        public float moveOut = -1;  // same for the non-shadow ring around it
        public float hidden;        // 0..1 chance the caster is out of view (cut off or covered)
        public float[] kind = new float[4];
        public boolean[] cells;
        /** Moves while its surroundings stay still. A static car beside it is then cover, not its caster. */
        public boolean hiddenMover() { return moveIn > .15f && moveOut >= 0 && moveOut < .06f && cast > .4f; }
    }

    /**
     * prob: 4*N*N floats, channels shadow / cast / caster-object / caster-out-of-frame.
     * gray, prevGray: N*N grey levels 0..255 of this and the previous frame, or null for a single photo.
     * aspect: source width / height, so shape guesses are not fooled by the square model input.
     */
    public static List<Blob> analyse(float[] prob, int[] gray, int[] prevGray, float aspect) {
        int nn = N * N;
        boolean[] sh = new boolean[nn];
        for (int i = 0; i < nn; i++) sh[i] = prob[i] > .5f;
        int[] label = new int[nn];
        int[] queue = new int[nn];
        List<Blob> out = new ArrayList<>();
        for (int s = 0; s < nn; s++) {
            if (!sh[s] || label[s] != 0) continue;
            Blob b = new Blob(); b.id = out.size() + 1; b.cells = new boolean[nn];
            b.minX = b.minY = N; b.maxX = b.maxY = -1;
            int qh = 0, qt = 0; queue[qt++] = s; label[s] = b.id;
            float cast = 0, orphan = 0;
            while (qh < qt) {
                int p = queue[qh++], x = p % N, y = p / N;
                b.cells[p] = true; b.area++; cast += prob[nn + p]; orphan += prob[3 * nn + p];
                b.minX = Math.min(b.minX, x); b.maxX = Math.max(b.maxX, x); b.minY = Math.min(b.minY, y); b.maxY = Math.max(b.maxY, y);
                int[] nb = {x > 0 ? p - 1 : -1, x < N - 1 ? p + 1 : -1, y > 0 ? p - N : -1, y < N - 1 ? p + N : -1};
                for (int q : nb) if (q >= 0 && sh[q] && label[q] == 0) { label[q] = b.id; queue[qt++] = q; }
            }
            if (b.area < MIN_AREA) continue;
            b.cast = cast / b.area;
            motion(b, sh, gray, prevGray);
            b.hidden = calibrate(orphan / b.area);
            if (b.hiddenMover()) b.hidden = Math.max(b.hidden, b.cast);
            b.kind = shape(b, aspect);
            out.add(b);
        }
        out.sort((a, c) -> Float.compare(c.hidden, a.hidden));
        return out;
    }

    /**
     * Training up-weighted the rare caster-out-of-frame class, so raw 0.5 over-fires (15% false alarms on test crops).
     * Raw 0.75 catches 68% of hidden casters at 3% false alarms (train/evaluate.py); map it to the app's 50% line.
     */
    static float calibrate(float v) { return v < .75f ? v / .75f * .5f : .5f + (v - .75f) / .25f * .5f; }

    static void motion(Blob b, boolean[] sh, int[] g, int[] pg) {
        if (pg == null) return;
        int ringN = 0, ringMove = 0, inMove = 0;
        for (int y = Math.max(0, b.minY - RING); y <= Math.min(N - 1, b.maxY + RING); y++)
            for (int x = Math.max(0, b.minX - RING); x <= Math.min(N - 1, b.maxX + RING); x++) {
                int p = y * N + x;
                if (b.cells[p]) { if (Math.abs(g[p] - pg[p]) > DIFF) inMove++; continue; }
                if (sh[p] || !near(b, x, y)) continue;
                ringN++; if (Math.abs(g[p] - pg[p]) > DIFF) ringMove++;
            }
        b.moveIn = inMove / (float) b.area; b.moveOut = ringN == 0 ? 0 : ringMove / (float) ringN;
    }

    static boolean near(Blob b, int x, int y) {
        for (int dy = -RING; dy <= RING; dy++)
            for (int dx = -RING; dx <= RING; dx++) {
                int xx = x + dx, yy = y + dy;
                if (xx >= 0 && yy >= 0 && xx < N && yy < N && b.cells[yy * N + xx]) return true;
            }
        return false;
    }

    /** Shape-based guess at the caster. shortcut: hand-tuned from shadow geometry; train a classifier on SOBA pairs to do better. */
    static float[] shape(Blob b, float aspect) {
        double sx = 0, sy = 0, n = b.area;
        for (int p = 0; p < N * N; p++) if (b.cells[p]) { sx += (p % N) * aspect; sy += p / N; }
        double mx = sx / n, my = sy / n, xx = 0, yy = 0, xy = 0;
        for (int p = 0; p < N * N; p++) if (b.cells[p]) {
            double dx = (p % N) * aspect - mx, dy = p / N - my; xx += dx * dx; yy += dy * dy; xy += dx * dy;
        }
        double t = (xx + yy) / 2, d = Math.sqrt(Math.max(0, t * t - (xx * yy - xy * xy)));
        double elong = Math.sqrt((t + d) / Math.max(t - d, 1e-6));          // long axis / short axis
        double size = n / (N * N);                                            // share of the frame
        double fill = n / ((b.maxX - b.minX + 1.0) * (b.maxY - b.minY + 1.0)); // how solid the box is
        double[] s = {
            bump(elong, 3.2, 1.4) * bump(size, .06, .08),                  // person: long, mid-size, thin
            bump(elong, 1.8, .8) * bump(size, .18, .15) * (.5 + fill),     // vehicle: blocky and big
            bump(elong, 1.5, 1.0) * bump(size, .015, .02),                 // small object / animal
            Math.max(bump(elong, 8, 3), bump(size, .45, .2))               // pole, wall, tree
        };
        double sum = 1e-9; for (double v : s) sum += v;
        float[] r = new float[4];
        for (int i = 0; i < 4; i++) r[i] = (float) (s[i] / sum);
        return r;
    }

    static double bump(double v, double mu, double sd) { double z = (v - mu) / sd; return Math.exp(-.5 * z * z) + .02; }

    /** Live alert needs a hidden mover in 3 of the last 5 frames, so one noisy frame does not fire it. */
    public static final class Debounce {
        private int bits;
        public boolean push(boolean hit) { bits = ((bits << 1) | (hit ? 1 : 0)) & 31; return Integer.bitCount(bits) >= 3; }
    }
}
