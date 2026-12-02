import com.faiz.shadow.Geo;
import com.faiz.shadow.ShadowLogic;
import com.faiz.shadow.Tracker;
import java.io.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.*;

/**
 * Runs recorded camera frames through the app's own logic (ShadowLogic, Geo, Tracker) and prints one JSON line per
 * frame. Several cameras are fused: every camera's shadows go onto one ground map around the vehicle and one tracker
 * follows them in the world frame. Used by bench/av2_bench.py.
 *
 * java Replay frames.txt maps.bin
 *   frames.txt: "frame <t_ns> <ego_x> <ego_y> <ego_yaw>" then one line per camera:
 *               "cam <name> <fx/w> <fy/h> <up_x> <up_y> <up_z> <height> <cam_x> <cam_y> <right_x> <right_y> <fwd_x> <fwd_y>"
 *               (up in camera coordinates; position and ground axes in the vehicle frame: x forward, y left)
 *   maps.bin:   per frame, per camera: 4*64*64 float32 little-endian model output, then 64*64 int16 big-endian grey.
 */
public class Replay {
    static final int N = ShadowLogic.N;

    public static void main(String[] a) throws IOException {
        List<String> lines = Files.readAllLines(Paths.get(a[0]));
        DataInputStream bin = new DataInputStream(new BufferedInputStream(new FileInputStream(a[1])));
        Map<String, int[]> prevGray = new HashMap<>();
        Map<String, ShadowLogic.Debounce> debounce = new HashMap<>();
        Tracker tracker = new Tracker();
        PrintStream out = new PrintStream(new FileOutputStream(FileDescriptor.out), true, "UTF-8");
        for (int i = 0; i < lines.size(); ) {
            String[] f = lines.get(i++).split(" ");
            long t = Long.parseLong(f[1]);
            double ex = Double.parseDouble(f[2]), ey = Double.parseDouble(f[3]), yaw = Double.parseDouble(f[4]);
            double cy = Math.cos(yaw), sy = Math.sin(yaw);
            boolean alert = false;
            List<String> quiet = new ArrayList<>(), shadows = new ArrayList<>();
            List<double[]> centres = new ArrayList<>(); List<Boolean> hidden = new ArrayList<>();
            while (i < lines.size() && lines.get(i).startsWith("cam ")) {
                String[] c = lines.get(i++).split(" ");
                String name = c[1];
                double[] v = new double[12];
                for (int k = 0; k < 12; k++) v[k] = Double.parseDouble(c[k + 2]);
                float[] prob = new float[4 * N * N]; int[] gray = new int[N * N];
                byte[] pb = new byte[4 * 4 * N * N]; bin.readFully(pb);
                ByteBuffer.wrap(pb).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(prob);
                for (int k = 0; k < N * N; k++) gray[k] = bin.readShort();
                List<ShadowLogic.Blob> blobs = ShadowLogic.analyse(prob, gray, prevGray.get(name));
                prevGray.put(name, gray);
                String q = ShadowLogic.quiet(prob, gray, Double.NaN);  // AV2 hides the date, so the sun is unknown
                quiet.add(q == null ? "null" : "\"" + q + "\"");
                boolean hit = false;
                for (ShadowLogic.Blob b : blobs) {
                    boolean mover = q == null && b.hiddenMover();
                    hit |= mover;
                    if (b.cast < .4f) continue;
                    Geo.Spot s = Geo.locate(b.cells, N, v[0], v[1], new double[]{v[2], v[3], v[4]}, v[5], Double.NaN, 0);
                    if (s == null) continue;
                    StringBuilder pts = new StringBuilder();
                    for (int k = 0; k < s.x.length; k += Math.max(1, s.x.length / 40)) {
                        double[] e = ego(v, s.x[k], s.y[k]);
                        pts.append(pts.length() == 0 ? "" : ",").append(String.format(Locale.US, "[%.2f,%.2f]", e[0], e[1]));
                    }
                    shadows.add(String.format(Locale.US, "{\"cam\":\"%s\",\"mover\":%b,\"hidden\":%b,\"points\":[%s]}", name, mover, b.hidden > .5f, pts));
                    double[] e = ego(v, s.cx, s.cy);
                    centres.add(new double[]{ex + e[0] * cy - e[1] * sy, ey + e[0] * sy + e[1] * cy});
                    hidden.add(q == null && (mover || b.hidden > .5f));  // caster not in view, by motion or by the model
                }
                alert |= debounce.computeIfAbsent(name, k -> new ShadowLogic.Debounce()).push(hit);
            }
            double[] wx = new double[centres.size()], wy = new double[centres.size()]; boolean[] wh = new boolean[centres.size()];
            for (int k = 0; k < wx.length; k++) { wx[k] = centres.get(k)[0]; wy[k] = centres.get(k)[1]; wh[k] = hidden.get(k); }
            StringBuilder tracks = new StringBuilder();
            boolean trackAlert = false;
            for (Tracker.Track tr : tracker.update(t / 1_000_000, wx, wy, wh)) {
                if (!tr.confirmed()) continue;
                boolean walker = hiddenWalker(tr);
                trackAlert |= walker;
                double dx = tr.x - ex, dy = tr.y - ey;
                double fx = dx * cy + dy * sy, ly = -dx * sy + dy * cy, vf = tr.vx * cy + tr.vy * sy, vl = -tr.vx * sy + tr.vy * cy;
                double cross = Tracker.crossTime(tr, ex, ey, Math.PI / 2 - yaw, 1.0);
                // same convention as the phone's stream: x to the right, y ahead
                tracks.append(tracks.length() == 0 ? "" : ",").append(String.format(Locale.US,
                        "{\"id\":%d,\"x\":%.2f,\"y\":%.2f,\"vx\":%.2f,\"vy\":%.2f,\"hidden\":%b,\"walker\":%b,\"cross_s\":%s}",
                        tr.id, -ly, fx, -vl, vf, tr.hidden, walker, Double.isNaN(cross) ? "null" : String.format(Locale.US, "%.2f", cross)));
            }
            out.println(String.format(Locale.US, "{\"t\":%d,\"source\":\"av2\",\"alert\":%b,\"track_alert\":%b,\"quiet\":[%s],\"shadows\":[%s],\"tracks\":[%s]}",
                    t, alert, trackAlert, String.join(",", quiet), String.join(",", shadows), tracks));
        }
    }

    /**
     * Experiment, not in the app: a shadow without a visible caster moving at 0.4-4 m/s for 0.8 s or more. On Argoverse 2
     * it warned about 0 of 68 hidden people and every one of its 21 alarms was false: shadow outlines flicker, and the
     * flicker looks like movement.
     */
    static boolean hiddenWalker(Tracker.Track t) { return t.hits >= 8 && t.hidden && t.speed() >= .4 && t.speed() <= 4; }

    /** Camera ground coordinates (x right, y ahead) -> vehicle frame (x forward, y left). */
    static double[] ego(double[] v, double x, double y) {
        return new double[]{v[6] + x * v[8] + y * v[10], v[7] + x * v[9] + y * v[11]};
    }
}
