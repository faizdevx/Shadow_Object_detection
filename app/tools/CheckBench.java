import com.faiz.shadow.Check;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/**
 * Sets the one-sun tolerance on simulated photos: posts of 0.5-2.2 m on flat ground in sun 15-70 degrees high, seen by
 * a camera 1.5 m up tilted 5-35 degrees down, in a 1000 x 750 picture. A person taps each shadow tip and post top with a
 * few pixels of error. Edited: one shadow turned 30-120 degrees around its post's foot.
 * java CheckBench     (real photos with known sun points are needed to confirm these numbers)
 */
public class CheckBench {
    static final double W = 1000, H = 750, F = 800;

    public static void main(String[] a) {
        for (double noise : new double[]{3, 6, 10})
            for (double tol : new double[]{.01, .02, .03}) {
                Random rnd = new Random(1); int scenes = 0, realBad = 0, fakeHit = 0, fakeNamed = 0, named = 0;
                while (scenes < 3000) {
                    List<double[]> real = new ArrayList<>(), fake = new ArrayList<>();
                    if (!scene(rnd, noise, real, fake)) continue;
                    scenes++;
                    Check.Result r = run(real, tol), f = run(fake, tol);
                    if (!r.agree()) realBad++;
                    if (!f.agree()) fakeHit++;
                    if (real.size() >= 4) { named++; if (f.odd == 0) fakeNamed++; }
                }
                System.out.println(String.format(Locale.US, "tap error %2.0f px, assumed tap error %3.1f%%: real flagged %4.1f%%, edited flagged %4.1f%%, turned shadow named %4.1f%% (of %d with 4+ shadows)",
                        noise, 100 * tol, 100. * realBad / scenes, 100. * fakeHit / scenes, 100. * fakeNamed / named, named));
            }
    }

    /** Check.oneSun with this tap error assumed. */
    static Check.Result run(List<double[]> pairs, double tol) { Check.tap = tol; return Check.oneSun(pairs, W, H); }

    /** 3-6 posts; pair 0 is the one turned in the edited copy. False if a point leaves the picture. */
    static boolean scene(Random rnd, double noise, List<double[]> real, List<double[]> fake) {
        double el = Math.toRadians(15 + 55 * rnd.nextDouble()), az = 2 * Math.PI * rnd.nextDouble();
        double tilt = Math.toRadians(5 + 30 * rnd.nextDouble()), camH = 1.5;
        double sx = -Math.sin(az) / Math.tan(el), sy = -Math.cos(az) / Math.tan(el);  // shadow per metre of height
        int n = 3 + rnd.nextInt(4);
        double turn = Math.toRadians((30 + 90 * rnd.nextDouble()) * (rnd.nextBoolean() ? 1 : -1));
        for (int i = 0; i < n; i++) {
            double x = -5 + 10 * rnd.nextDouble(), y = 4 + 14 * rnd.nextDouble(), h = .5 + 1.7 * rnd.nextDouble();
            double tx = x + h * sx, ty = y + h * sy;
            double[] top = px(x, y, h, tilt, camH), tip = px(tx, ty, 0, tilt, camH);
            double c = Math.cos(turn), s = Math.sin(turn);
            double[] tip2 = px(x + c * (tx - x) - s * (ty - y), y + s * (tx - x) + c * (ty - y), 0, tilt, camH);
            if (top == null || tip == null || tip2 == null || Math.hypot(top[0] - tip[0], top[1] - tip[1]) < 40) return false;
            real.add(new double[]{tip[0] + noise * rnd.nextGaussian(), tip[1] + noise * rnd.nextGaussian(), top[0] + noise * rnd.nextGaussian(), top[1] + noise * rnd.nextGaussian()});
            double[] t = i == 0 ? tip2 : tip;
            fake.add(new double[]{t[0] + noise * rnd.nextGaussian(), t[1] + noise * rnd.nextGaussian(), top[0] + noise * rnd.nextGaussian(), top[1] + noise * rnd.nextGaussian()});
        }
        return true;
    }

    /** Ground point (x right, y ahead, z up) to pixels, or null outside the picture. */
    static double[] px(double x, double y, double z, double tilt, double camH) {
        double zc = y * Math.cos(tilt) + (camH - z) * Math.sin(tilt), yc = -y * Math.sin(tilt) + (camH - z) * Math.cos(tilt);
        if (zc < .5) return null;
        double u = W / 2 + F * x / zc, v = H / 2 + F * yc / zc;
        return u < 0 || v < 0 || u > W || v > H ? null : new double[]{u, v};
    }
}
