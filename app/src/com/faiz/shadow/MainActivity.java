package com.faiz.shadow;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.*;
import android.graphics.drawable.BitmapDrawable;
import android.graphics.drawable.GradientDrawable;
import android.hardware.camera2.*;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Bundle;
import android.util.Size;
import android.view.Gravity;
import android.view.Surface;
import android.view.TextureView;
import android.view.View;
import android.view.ViewGroup;
import android.widget.*;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    static final int S = 256, N = ShadowLogic.N, PICK = 1;
    static final int BG = 0xFF0D0E11, CARD = 0xFF17191E, TEXT = 0xFFECEDEF, DIM = 0xFF8A8F98,
            BLUE = 0xFF7AA2FF, CORAL = 0xFFFF6B5A, OK = 0xFF5AD19A;

    final ExecutorService worker = Executors.newSingleThreadExecutor();
    OrtEnvironment env; OrtSession session, casterModel;
    FrameLayout livePage; ScrollView photoPage; TextureView preview; ImageView overlay, photo;
    TextView status, verdict, tabLive, tabPhoto; LinearLayout results;
    CameraDevice camera; boolean live = true, running; int[] prevGray;
    final ShadowLogic.Debounce debounce = new ShadowLogic.Debounce();

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().setStatusBarColor(BG); getWindow().setNavigationBarColor(BG);
        setContentView(ui());
        worker.execute(() -> {
            try {
                env = OrtEnvironment.getEnvironment();
                casterModel = env.createSession(asset("caster.onnx"), new OrtSession.SessionOptions());
                session = env.createSession(asset("shadow.onnx"), new OrtSession.SessionOptions()); // set last: it gates inference
            } catch (Exception e) { runOnUiThread(() -> pill("Model failed to load: " + e.getMessage(), CORAL)); }
        });
    }

    // ---------- UI ----------
    View ui() {
        FrameLayout root = new FrameLayout(this); root.setBackgroundColor(BG);
        int w = getResources().getDisplayMetrics().widthPixels;

        livePage = new FrameLayout(this);
        FrameLayout stage = new FrameLayout(this);
        preview = new TextureView(this); overlay = new ImageView(this); overlay.setScaleType(ImageView.ScaleType.FIT_XY);
        stage.addView(preview, match()); stage.addView(overlay, match());
        stage.setClipToOutline(true); stage.setBackground(round(BG, dp(20)));
        livePage.addView(stage, new FrameLayout.LayoutParams(w, w * 4 / 3, Gravity.CENTER)); // camera preview is 4:3
        preview.setSurfaceTextureListener(new TextureView.SurfaceTextureListener() {
            public void onSurfaceTextureAvailable(SurfaceTexture s, int a, int c) { startCamera(); }
            public void onSurfaceTextureSizeChanged(SurfaceTexture s, int a, int c) {}
            public boolean onSurfaceTextureDestroyed(SurfaceTexture s) { return true; }
            public void onSurfaceTextureUpdated(SurfaceTexture s) {}
        });
        root.addView(livePage, match());

        photoPage = new ScrollView(this); photoPage.setVisibility(View.GONE);
        LinearLayout col = new LinearLayout(this); col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding(dp(16), dp(36), dp(16), dp(120));
        verdict = text("", 14, TEXT); verdict.setPadding(dp(18), dp(10), dp(18), dp(10)); verdict.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams vp = new LinearLayout.LayoutParams(-2, -2); vp.gravity = Gravity.CENTER_HORIZONTAL; vp.bottomMargin = dp(20);
        col.addView(verdict, vp);
        photo = new ImageView(this); photo.setAdjustViewBounds(true); photo.setClipToOutline(true); photo.setBackground(round(CARD, dp(20)));
        photo.setOnClickListener(v -> pick());
        col.addView(photo, new LinearLayout.LayoutParams(-1, -2));
        results = new LinearLayout(this); results.setOrientation(LinearLayout.VERTICAL);
        col.addView(results, new LinearLayout.LayoutParams(-1, -2));
        photoPage.addView(col);
        root.addView(photoPage, match());

        status = text("", 14, TEXT); status.setPadding(dp(18), dp(10), dp(18), dp(10)); status.setGravity(Gravity.CENTER);
        FrameLayout.LayoutParams sp = new FrameLayout.LayoutParams(-2, -2, Gravity.TOP | Gravity.CENTER_HORIZONTAL);
        sp.topMargin = dp(36); sp.leftMargin = sp.rightMargin = dp(16);
        root.addView(status, sp);

        LinearLayout tabs = new LinearLayout(this); tabs.setBackground(round(CARD, dp(28))); tabs.setPadding(dp(4), dp(4), dp(4), dp(4));
        tabLive = tab("Live"); tabPhoto = tab("Photo");
        tabs.addView(tabLive); tabs.addView(tabPhoto);
        tabLive.setOnClickListener(v -> mode(true)); tabPhoto.setOnClickListener(v -> mode(false));
        FrameLayout.LayoutParams tp = new FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        tp.bottomMargin = dp(32);
        root.addView(tabs, tp);
        mode(true);
        return root;
    }

    void mode(boolean toLive) {
        live = toLive;
        livePage.setVisibility(live ? View.VISIBLE : View.GONE); photoPage.setVisibility(live ? View.GONE : View.VISIBLE);
        status.setVisibility(live ? View.VISIBLE : View.GONE); // in Photo the verdict scrolls with the page instead of covering it
        tabLive.setBackground(live ? round(TEXT, dp(24)) : null); tabLive.setTextColor(live ? BG : DIM);
        tabPhoto.setBackground(live ? null : round(TEXT, dp(24))); tabPhoto.setTextColor(live ? DIM : BG);
        if (live) { pill("Point at a scene with shadows", CARD); startCamera(); }
        else {
            stopCamera();
            if (photo.getDrawable() == null) { photo.setImageBitmap(null); emptyPhoto(); }
            if (photo.getDrawable() == null) pill("Photo analysis", CARD);
        }
    }

    void emptyPhoto() {
        photo.setMinimumHeight(dp(320)); photo.setScaleType(ImageView.ScaleType.CENTER);
        results.removeAllViews();
        TextView t = text("Upload a photo to see every shadow, whether its caster is in view, and what the hidden caster may be.", 15, DIM);
        t.setPadding(dp(4), dp(20), dp(4), 0); results.addView(t);
        TextView go = text("Choose photo", 15, BG); go.setGravity(Gravity.CENTER); go.setPadding(0, dp(14), 0, dp(14));
        go.setBackground(round(TEXT, dp(24))); go.setOnClickListener(v -> pick());
        LinearLayout.LayoutParams gp = new LinearLayout.LayoutParams(-1, -2); gp.topMargin = dp(20); results.addView(go, gp);
    }

    void pill(String s, int bg) {
        TextView t = live ? status : verdict; // each page has its own, so Live updates never leak into Photo
        t.setText(s); t.setBackground(round(bg, dp(22))); t.setTextColor(bg == CARD ? TEXT : BG);
    }

    // ---------- live camera ----------
    void startCamera() {
        if (!live || camera != null || !preview.isAvailable()) return;
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, 0); return;
        }
        try {
            CameraManager cm = getSystemService(CameraManager.class);
            String id = null;
            for (String c : cm.getCameraIdList())
                if (cm.getCameraCharacteristics(c).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK) { id = c; break; }
            if (id == null) id = cm.getCameraIdList()[0];
            Size size = new Size(1280, 960);
            for (Size s : cm.getCameraCharacteristics(id).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP).getOutputSizes(SurfaceTexture.class))
                if (s.getWidth() * 3 == s.getHeight() * 4 && s.getWidth() <= 1280) { size = s; break; } // largest 4:3 up to 1280 (list is descending)
            final Size sz = size;
            cm.openCamera(id, new CameraDevice.StateCallback() {
                public void onOpened(CameraDevice d) {
                    camera = d;
                    try {
                        SurfaceTexture st = preview.getSurfaceTexture(); st.setDefaultBufferSize(sz.getWidth(), sz.getHeight());
                        Surface surf = new Surface(st);
                        CaptureRequest.Builder rb = d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW); rb.addTarget(surf);
                        rb.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                        d.createCaptureSession(Collections.singletonList(surf), new CameraCaptureSession.StateCallback() {
                            public void onConfigured(CameraCaptureSession s) {
                                try { s.setRepeatingRequest(rb.build(), null, null); running = true; prevGray = null; tick(); }
                                catch (Exception e) { pill("Camera error", CORAL); }
                            }
                            public void onConfigureFailed(CameraCaptureSession s) { pill("Camera error", CORAL); }
                        }, null);
                    } catch (Exception e) { pill("Camera error", CORAL); }
                }
                public void onDisconnected(CameraDevice d) { d.close(); camera = null; }
                public void onError(CameraDevice d, int e) { d.close(); camera = null; }
            }, null);
        } catch (Exception e) { pill("Camera error: " + e.getMessage(), CORAL); }
    }

    void stopCamera() { running = false; if (camera != null) { camera.close(); camera = null; } overlay.setImageDrawable(null); }

    @Override public void onRequestPermissionsResult(int r, String[] p, int[] g) {
        if (g.length > 0 && g[0] == PackageManager.PERMISSION_GRANTED) startCamera();
        else pill("Camera permission is needed for Live", CORAL);
    }

    /** One frame: grab a small bitmap on the UI thread, infer on the worker, draw, repeat. */
    void tick() {
        if (!running || !live) return;
        if (session == null) { preview.postDelayed(this::tick, 200); return; }
        Bitmap frame = preview.getBitmap(S * 3 / 4, S);
        worker.execute(() -> {
            try {
                float[] prob = infer(frame); int[] gray = gray(frame);
                List<ShadowLogic.Blob> blobs = ShadowLogic.analyse(prob, gray, prevGray);
                prevGray = gray;
                boolean hit = false; for (ShadowLogic.Blob b : blobs) hit |= b.hiddenMover();
                boolean alert = debounce.push(hit);
                Bitmap ov = overlayBitmap(prob, blobs);
                runOnUiThread(() -> {
                    if (!running) return;
                    BitmapDrawable d = new BitmapDrawable(getResources(), ov); d.setFilterBitmap(true); overlay.setImageDrawable(d);
                    if (alert) pill("Hidden mover — a shadow moves with no one in view", CORAL);
                    else if (blobs.isEmpty()) pill("No shadows in view", CARD);
                    else pill(blobs.size() + (blobs.size() == 1 ? " shadow" : " shadows") + " · casters in view", CARD);
                    preview.post(this::tick);
                });
            } catch (Exception e) { runOnUiThread(() -> pill("Inference error: " + e.getMessage(), CORAL)); }
        });
    }

    @Override protected void onResume() { super.onResume(); if (live) startCamera(); }
    @Override protected void onPause() { stopCamera(); super.onPause(); }

    // ---------- photo ----------
    void pick() { startActivityForResult(new Intent(Intent.ACTION_GET_CONTENT).setType("image/*"), PICK); }

    @Override protected void onActivityResult(int req, int res, Intent data) {
        if (req != PICK || res != RESULT_OK || data == null || data.getData() == null) return;
        Uri uri = data.getData();
        pill("Reading shadows…", CARD);
        worker.execute(() -> {
            try {
                Bitmap img = load(uri);
                while (session == null) Thread.sleep(100);
                float[] prob = infer(img);
                List<ShadowLogic.Blob> blobs = ShadowLogic.analyse(prob, null, null);
                for (int i = 0; i < Math.min(4, blobs.size()); i++) blobs.get(i).kind = caster(img, blobs.get(i));
                Bitmap shown = img.copy(Bitmap.Config.ARGB_8888, true);
                Canvas c = new Canvas(shown);
                c.drawBitmap(overlayBitmap(prob, blobs), null, new Rect(0, 0, shown.getWidth(), shown.getHeight()), new Paint(Paint.FILTER_BITMAP_FLAG));
                labels(c, blobs, shown.getWidth(), shown.getHeight());
                runOnUiThread(() -> { photo.setScaleType(ImageView.ScaleType.FIT_CENTER); photo.setMinimumHeight(0); photo.setImageBitmap(shown); report(prob, blobs); });
            } catch (Exception e) { runOnUiThread(() -> pill("Could not read that image", CORAL)); }
        });
    }

    void report(float[] prob, List<ShadowLogic.Blob> blobs) {
        results.removeAllViews();
        int cover = 0; for (int i = 0; i < N * N; i++) if (prob[i] > .5f) cover++;
        ShadowLogic.Blob top = blobs.isEmpty() ? null : blobs.get(0);
        boolean hidden = top != null && top.hidden > .5f;
        pill(top == null ? "No shadows found" : hidden ? "Shadow A has no visible caster" : "Every shadow has a visible caster", hidden ? CORAL : top == null ? CARD : OK);

        LinearLayout sum = new LinearLayout(this); sum.setPadding(0, dp(20), 0, dp(8));
        sum.addView(stat(Math.round(100f * cover / (N * N)) + "%", "of the image is shadow"), new LinearLayout.LayoutParams(0, -2, 1));
        sum.addView(stat(String.valueOf(blobs.size()), blobs.size() == 1 ? "shadow region" : "shadow regions"), new LinearLayout.LayoutParams(0, -2, 1));
        results.addView(sum);

        for (int i = 0; i < Math.min(4, blobs.size()); i++) {
            ShadowLogic.Blob b = blobs.get(i);
            LinearLayout card = new LinearLayout(this); card.setOrientation(LinearLayout.VERTICAL);
            card.setBackground(round(CARD, dp(18))); card.setPadding(dp(18), dp(16), dp(18), dp(16));
            LinearLayout head = new LinearLayout(this); head.setGravity(Gravity.CENTER_VERTICAL);
            TextView id = text(String.valueOf((char) ('A' + i)), 15, BG); id.setGravity(Gravity.CENTER);
            id.setBackground(round(b.hidden > .5f ? CORAL : BLUE, dp(14)));
            head.addView(id, new LinearLayout.LayoutParams(dp(28), dp(28)));
            TextView h = text("  Caster out of view", 16, TEXT); head.addView(h, new LinearLayout.LayoutParams(0, -2, 1));
            head.addView(text(pct(b.hidden), 22, b.hidden > .5f ? CORAL : TEXT));
            card.addView(head);
            TextView sub = text("Cast shadow " + pct(b.cast) + "  ·  " + (b.hidden > .5f ? "caster cut off or covered" : "caster in view"), 13, DIM); sub.setPadding(0, dp(6), 0, dp(12));
            card.addView(sub);
            card.addView(text("If hidden, it may be", 13, DIM));
            Integer[] order = new Integer[ShadowLogic.KINDS.length];
            for (int k = 0; k < order.length; k++) order[k] = k;
            Arrays.sort(order, (x, y) -> Float.compare(b.kind[y], b.kind[x]));
            for (int k : Arrays.copyOf(order, 4)) card.addView(bar(ShadowLogic.KINDS[k], b.kind[k], b.hidden > .5f ? CORAL : BLUE));
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2); lp.topMargin = dp(12);
            results.addView(card, lp);
        }
        TextView note = text("Caster guesses come from a model that reads the shadow alone. Shadows stretch and blur in low light, so treat them as estimates.", 12, DIM);
        note.setPadding(dp(4), dp(16), dp(4), 0); results.addView(note);
        TextView again = text("Choose another photo", 15, TEXT); again.setGravity(Gravity.CENTER); again.setPadding(0, dp(14), 0, dp(14));
        again.setBackground(round(CARD, dp(24))); again.setOnClickListener(v -> pick());
        LinearLayout.LayoutParams ap = new LinearLayout.LayoutParams(-1, -2); ap.topMargin = dp(20); results.addView(again, ap);
    }

    Bitmap load(Uri uri) throws Exception {
        byte[] bytes;
        try (InputStream in = getContentResolver().openInputStream(uri)) { bytes = readAll(in); }
        BitmapFactory.Options o = new BitmapFactory.Options(); o.inJustDecodeBounds = true;
        BitmapFactory.decodeByteArray(bytes, 0, bytes.length, o);
        o.inJustDecodeBounds = false; o.inSampleSize = 1;
        while (Math.max(o.outWidth, o.outHeight) / o.inSampleSize > 1600) o.inSampleSize *= 2;
        Bitmap b = BitmapFactory.decodeByteArray(bytes, 0, bytes.length, o);
        if (b == null) throw new IllegalArgumentException("not an image");
        int rot;
        try (InputStream in = new java.io.ByteArrayInputStream(bytes)) {
            int or = new ExifInterface(in).getAttributeInt(ExifInterface.TAG_ORIENTATION, 1);
            rot = or == 6 ? 90 : or == 3 ? 180 : or == 8 ? 270 : 0;
        }
        if (rot == 0) return b;
        Matrix m = new Matrix(); m.postRotate(rot);
        return Bitmap.createBitmap(b, 0, 0, b.getWidth(), b.getHeight(), m, true);
    }

    // ---------- model ----------
    /**
     * Caster model on one shadow: a square crop around it (margin 25%, slid inside the photo) plus its mask,
     * the same input train/caster.py crop() builds. Returns probabilities over ShadowLogic.KINDS.
     */
    float[] caster(Bitmap img, ShadowLogic.Blob b) throws Exception {
        final int C = 112;
        int W = img.getWidth(), H = img.getHeight();
        float x0 = b.minX * W / (float) N, x1 = (b.maxX + 1) * W / (float) N, y0 = b.minY * H / (float) N, y1 = (b.maxY + 1) * H / (float) N;
        int side = (int) Math.min(Math.max(x1 - x0, y1 - y0) * 1.5f + 2, Math.min(W, H));
        int cx = (int) Math.max(0, Math.min((x0 + x1 - side) / 2, W - side)), cy = (int) Math.max(0, Math.min((y0 + y1 - side) / 2, H - side));
        Bitmap c = Bitmap.createScaledBitmap(Bitmap.createBitmap(img, cx, cy, side, side), C, C, true);
        int[] px = new int[C * C]; c.getPixels(px, 0, C, 0, 0, C, C);
        FloatBuffer fb = FloatBuffer.allocate(4 * C * C);
        for (int ch = 0; ch < 3; ch++) for (int p : px) fb.put((p >> (16 - 8 * ch)) & 255);
        for (int i = 0; i < C * C; i++) {  // mask from the 64x64 map, nearest cell
            int gx = (int) ((cx + (i % C + .5f) * side / C) * N / W), gy = (int) ((cy + (i / C + .5f) * side / C) * N / H);
            fb.put(gx < N && gy < N && b.cells[gy * N + gx] ? 255f : 0f);
        }
        fb.rewind();
        try (OnnxTensor t = OnnxTensor.createTensor(env, fb, new long[]{1, 4, C, C});
             OrtSession.Result r = casterModel.run(Collections.singletonMap("crop", t))) {
            float[] out = new float[ShadowLogic.KINDS.length];
            ((OnnxTensor) r.get(0)).getFloatBuffer().get(out);
            return out;
        }
    }

    float[] infer(Bitmap src) throws Exception {
        Bitmap b = Bitmap.createScaledBitmap(src, S, S, true);
        int[] px = new int[S * S]; b.getPixels(px, 0, S, 0, 0, S, S);
        FloatBuffer fb = FloatBuffer.allocate(3 * S * S);
        for (int c = 0; c < 3; c++) for (int p : px) fb.put((p >> (16 - 8 * c)) & 255); // RGB planes, 0..255
        fb.rewind();
        try (OnnxTensor t = OnnxTensor.createTensor(env, fb, new long[]{1, 3, S, S});
             OrtSession.Result r = session.run(Collections.singletonMap("img", t))) {
            float[] out = new float[4 * N * N];
            ((OnnxTensor) r.get(0)).getFloatBuffer().get(out);
            return out;
        }
    }

    static int[] gray(Bitmap src) {
        Bitmap b = Bitmap.createScaledBitmap(src, N, N, true);
        int[] px = new int[N * N]; b.getPixels(px, 0, N, 0, 0, N, N);
        for (int i = 0; i < px.length; i++) { int p = px[i]; px[i] = (((p >> 16) & 255) * 3 + ((p >> 8) & 255) * 6 + (p & 255)) / 10; }
        return px;
    }

    /** Shadows tinted blue, shadows without a visible caster tinted coral. */
    static Bitmap overlayBitmap(float[] prob, List<ShadowLogic.Blob> blobs) {
        int[] px = new int[N * N];
        for (int i = 0; i < N * N; i++) if (prob[i] > .5f) px[i] = (Math.round(Math.min(1, prob[i]) * 110) << 24) | (BLUE & 0xFFFFFF);
        for (ShadowLogic.Blob b : blobs) if (b.hidden > .5f)
            for (int i = 0; i < N * N; i++) if (b.cells[i]) px[i] = (150 << 24) | (CORAL & 0xFFFFFF);
        return Bitmap.createBitmap(px, N, N, Bitmap.Config.ARGB_8888);
    }

    void labels(Canvas c, List<ShadowLogic.Blob> blobs, int w, int h) {
        Paint bg = new Paint(Paint.ANTI_ALIAS_FLAG), fg = new Paint(Paint.ANTI_ALIAS_FLAG);
        float r = Math.max(w, h) / 40f;
        fg.setColor(BG); fg.setTextSize(r * 1.1f); fg.setTextAlign(Paint.Align.CENTER); fg.setTypeface(Typeface.DEFAULT_BOLD);
        for (int i = 0; i < Math.min(4, blobs.size()); i++) {
            ShadowLogic.Blob b = blobs.get(i);
            float x = (b.minX + b.maxX + 1) / 2f * w / N, y = (b.minY + b.maxY + 1) / 2f * h / N;
            bg.setColor(b.hidden > .5f ? CORAL : BLUE);
            c.drawCircle(x, y, r, bg); c.drawText(String.valueOf((char) ('A' + i)), x, y + r * .38f, fg);
        }
    }

    // ---------- small view helpers ----------
    View stat(String big, String small) {
        LinearLayout l = new LinearLayout(this); l.setOrientation(LinearLayout.VERTICAL);
        TextView b = text(big, 28, TEXT); b.setTypeface(Typeface.create("sans-serif-light", Typeface.NORMAL));
        l.addView(b); l.addView(text(small, 13, DIM)); return l;
    }

    View bar(String label, float v, int color) {
        LinearLayout l = new LinearLayout(this); l.setOrientation(LinearLayout.VERTICAL); l.setPadding(0, dp(8), 0, 0);
        LinearLayout row = new LinearLayout(this);
        row.addView(text(label, 14, TEXT), new LinearLayout.LayoutParams(0, -2, 1)); row.addView(text(pct(v), 14, DIM));
        l.addView(row);
        LinearLayout track = new LinearLayout(this); track.setBackground(round(0xFF24272E, dp(3)));
        View fill = new View(this); fill.setBackground(round(color, dp(3)));
        track.addView(fill, new LinearLayout.LayoutParams(0, -1, Math.max(v, .01f)));
        track.addView(new View(this), new LinearLayout.LayoutParams(0, -1, Math.max(1 - v, .0001f)));
        LinearLayout.LayoutParams tp = new LinearLayout.LayoutParams(-1, dp(6)); tp.topMargin = dp(5);
        l.addView(track, tp);
        return l;
    }

    TextView tab(String s) {
        TextView t = text(s, 15, DIM); t.setGravity(Gravity.CENTER); t.setPadding(dp(26), dp(10), dp(26), dp(10)); return t;
    }

    TextView text(String s, int sp, int color) { TextView t = new TextView(this); t.setText(s); t.setTextSize(sp); t.setTextColor(color); return t; }
    static String pct(float v) { return Math.round(v * 100) + "%"; }
    static GradientDrawable round(int color, int r) { GradientDrawable g = new GradientDrawable(); g.setColor(color); g.setCornerRadius(r); return g; }
    static FrameLayout.LayoutParams match() { return new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT); }
    int dp(float v) { return Math.round(v * getResources().getDisplayMetrics().density); }

    byte[] asset(String name) throws Exception { try (InputStream in = getAssets().open(name)) { return readAll(in); } }
    static byte[] readAll(InputStream in) throws Exception {
        ByteArrayOutputStream o = new ByteArrayOutputStream(); byte[] buf = new byte[1 << 16]; int n;
        while ((n = in.read(buf)) > 0) o.write(buf, 0, n);
        return o.toByteArray();
    }
}
