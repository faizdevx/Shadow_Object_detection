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

    /** Classes of the caster model (train/caster.py KINDS), same order. */
    public static final String[] KINDS = {"Person", "Vehicle", "Bike / motorbike", "Animal", "Pole / sign", "Other object"};
    /**
     * Exact names worth showing: {index in the model output, broad kind, name}. The output is KINDS, then train/exact.py EX.
     * Only names right at least 84% of the time on hand-checked photos, above the limit in EXACT_MIN.
     */
    static final Object[][] EXACT = {{7, 1, "car"}, {10, 2, "bicycle"}, {12, 3, "bird"}};
    static final float[] EXACT_MIN = {.5f, .6f, .7f};

    /** Name for broad kind k, e.g. "Vehicle: car" when the model is sure enough of the exact one. */
    static String name(float[] prob, int k) {
        for (int i = 0; i < EXACT.length; i++)
            if ((int) EXACT[i][1] == k && prob[(int) EXACT[i][0]] >= EXACT_MIN[i]) return KINDS[k] + ": " + EXACT[i][2];
        return KINDS[k];
    }

    public static final class Blob {
        public int id, area, minX, minY, maxX, maxY;
        public float cast;          // mean cast-shadow probability over the blob
        public float moveIn = -1;   // share of blob cells that changed since last frame (-1 = no previous frame)
        public float moveOut = -1;  // same for the non-shadow ring around it
        public float hidden;        // 0..1 chance the caster is out of view (cut off or covered)
        public float[] kind;        // caster class probabilities, filled by the caster model (photo mode)
        public boolean[] cells;
        /** Moves while its surroundings stay still. A static car beside it is then cover, not its caster. */
        public boolean hiddenMover() { return moveIn > .15f && moveOut >= 0 && moveOut < .06f && cast > .4f; }
    }

    /**
     * prob: 4*N*N floats, channels shadow / cast / caster-object / caster-out-of-frame.
     * gray, prevGray: N*N grey levels 0..255 of this and the previous frame, or null for a single photo.
     */
    public static List<Blob> analyse(float[] prob, int[] gray, int[] prevGray) {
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

    /**
     * Why shadows can't be trusted in this frame, or null when they can. gray: N*N grey levels; sunElevation in
     * degrees, NaN when unknown. Night has no sun; cloud and deep shade make shadows barely darker than the ground
     * beside them; wet or shiny ground throws glare that looks like light and dark patches.
     * shortcut: thresholds set by hand on a few frames; tune them on real recordings.
     */
    public static String quiet(float[] prob, int[] gray, double sunElevation) {
        int nn = N * N;
        long sum = 0; for (int g : gray) sum += g;
        if (sum / nn < 35) return "Too dark";
        // sun down and a dim scene: streetlights or dusk. A bright scene after sunset has its own lamp (the desk test)
        if (sunElevation < Geo.MIN_SUN && sum / nn < 90) return "No direct sun";
        int glare = 0;
        for (int i = nn / 2; i < nn; i++) if (gray[i] >= 245) glare++;  // ground is in the lower half
        if (glare > .05 * nn / 2) return "Glare on the ground";
        double in = 0, out = 0; int ni = 0, no = 0;
        for (int i = 0; i < nn; i++) {
            if (prob[i] > .7f && prob[nn + i] > .4f) { in += gray[i]; ni++; }
            else if (prob[i] < .2f && nearShadow(prob, i % N, i / N)) { out += gray[i]; no++; }
        }
        if (ni >= MIN_AREA && no > 0 && in / ni > .8 * out / no) return "Light too soft for clear shadows";
        return null;
    }

    static boolean nearShadow(float[] prob, int x, int y) {
        for (int dy = -2; dy <= 2; dy++)
            for (int dx = -2; dx <= 2; dx++) {
                int xx = x + dx, yy = y + dy;
                if (xx >= 0 && yy >= 0 && xx < N && yy < N && prob[yy * N + xx] > .7f && prob[N * N + yy * N + xx] > .4f) return true;
            }
        return false;
    }

    /** Live alert needs a hidden mover in 3 of the last 5 frames, so one noisy frame does not fire it. */
    public static final class Debounce {
        private int bits;
        public boolean push(boolean hit) { bits = ((bits << 1) | (hit ? 1 : 0)) & 31; return Integer.bitCount(bits) >= 3; }
    }
}
