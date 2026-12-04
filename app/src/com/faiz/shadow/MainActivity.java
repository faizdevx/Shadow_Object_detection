package com.faiz.shadow;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.widget.EditText;
import android.content.pm.PackageManager;
import android.hardware.GeomagneticField;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.location.Location;
import android.location.LocationListener;
import android.location.LocationManager;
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
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.nio.FloatBuffer;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity implements SensorEventListener {
    static final int S = 256, N = ShadowLogic.N, PICK = 1;
    static final int BG = 0xFF0D0E11, CARD = 0xFF17191E, TEXT = 0xFFECEDEF, DIM = 0xFF8A8F98,
            BLUE = 0xFF7AA2FF, CORAL = 0xFFFF6B5A, OK = 0xFF5AD19A;

    final ExecutorService worker = Executors.newSingleThreadExecutor();
    OrtEnvironment env; volatile OrtSession session; OrtSession casterModel, shadowFp32, shadowInt8;
    FrameLayout livePage; ScrollView photoPage, guide; TextureView preview; ImageView overlay, photo;
    TextView status, verdict, tabLive, tabPhoto; LinearLayout results;
    CameraDevice camera; boolean live = true, running; int[] prevGray;
    final ShadowLogic.Debounce debounce = new ShadowLogic.Debounce();

    static final double PATH_HALF_WIDTH = 1.0;  // metres either side of straight ahead: a car's half width
    static final double[] HEIGHTS = {0.3, 0.5, 1.0, 1.4, 1.8, 2.5};  // camera above the ground, tap the live map to change
    GroundMap liveMap; int heightIndex = 3; boolean askedPermissions;
    double liveFx = 1.0, liveFy = 0.75;  // focal length / preview width and height, replaced by the camera's own
    volatile float[] rotation; volatile Location location;
    long photoTime; double photoLat, photoLon, photoHeading, photoF35;  // from the picked photo's EXIF
    final Tracker tracker = new Tracker();
    String photoQuiet;
    Bitmap photoBase; final List<double[]> sunPairs = new ArrayList<>(); double[] tipTap; boolean marking; TextView checkSays;
    double msPerFrame;  // smoothed inference time, shown on the map so the phone can be timed
    DatagramSocket socket; InetAddress streamHost; int streamPort;  // optional JSON stream, off unless set

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().setStatusBarColor(BG); getWindow().setNavigationBarColor(BG);
        setContentView(ui());
        worker.execute(() -> {
            try {
                env = OrtEnvironment.getEnvironment();
                casterModel = env.createSession(asset("caster.onnx"), new OrtSession.SessionOptions());
                shadowFp32 = env.createSession(asset("shadow.onnx"), new OrtSession.SessionOptions());
                shadowInt8 = env.createSession(asset("shadow_int8.onnx"), new OrtSession.SessionOptions());
                session = shadowFp32;  // set last: it gates inference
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
        liveMap = new GroundMap(this);
        liveMap.setOnClickListener(v -> heightIndex = (heightIndex + 1) % HEIGHTS.length);
        liveMap.setOnLongClickListener(v -> { askStream(); return true; });
        liveMap.setLongClickable(true);
        FrameLayout.LayoutParams mp = new FrameLayout.LayoutParams(dp(160), dp(180), Gravity.BOTTOM | Gravity.RIGHT);
        mp.rightMargin = mp.bottomMargin = dp(8);
        stage.addView(liveMap, mp);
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
        photo.setOnTouchListener((v, e) -> {  // while checking shadows, taps mark points instead of picking a photo
            if (!marking) return false;
            if (e.getAction() == android.view.MotionEvent.ACTION_UP) tap(e.getX(), e.getY());
            return true;
        });
        col.addView(photo, new LinearLayout.LayoutParams(-1, -2));
        results = new LinearLayout(this); results.setOrientation(LinearLayout.VERTICAL);
        col.addView(results, new LinearLayout.LayoutParams(-1, -2));
        photoPage.addView(col);
        root.addView(photoPage, match());

        status = text("", 14, TEXT); status.setPadding(dp(18), dp(10), dp(18), dp(10)); status.setGravity(Gravity.CENTER);
        FrameLayout.LayoutParams sp = new FrameLayout.LayoutParams(-2, -2, Gravity.TOP | Gravity.CENTER_HORIZONTAL);
        sp.topMargin = dp(36); sp.leftMargin = sp.rightMargin = dp(16);
        root.addView(status, sp);
        status.setOnLongClickListener(v -> {  // swap shadow models to compare their speed on this phone
            if (shadowInt8 != null) session = session == shadowInt8 ? shadowFp32 : shadowInt8;
            msPerFrame = 0; return true;
        });

        LinearLayout tabs = new LinearLayout(this); tabs.setBackground(round(CARD, dp(28))); tabs.setPadding(dp(4), dp(4), dp(4), dp(4));
        tabLive = tab("Live"); tabPhoto = tab("Photo");
        tabs.addView(tabLive); tabs.addView(tabPhoto);
        tabLive.setOnClickListener(v -> mode(true)); tabPhoto.setOnClickListener(v -> mode(false));
        FrameLayout.LayoutParams tp = new FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        tp.bottomMargin = dp(32);
        root.addView(tabs, tp);
        TextView help = tab("Guide"); tabs.addView(help); help.setOnClickListener(v -> guide(true));
        guide = guideView(); guide.setVisibility(View.GONE); root.addView(guide, match());
        mode(true);
        if (!getSharedPreferences("shadow", MODE_PRIVATE).getBoolean("guideSeen", false)) guide(true);
        return root;
    }

    void guide(boolean show) {
        guide.setVisibility(show ? View.VISIBLE : View.GONE);
        if (show) { guide.scrollTo(0, 0); stopCamera(); return; }
        getSharedPreferences("shadow", MODE_PRIVATE).edit().putBoolean("guideSeen", true).apply();
        startCamera();  // does nothing in Photo; on first launch this is when the camera permission is asked
    }

    @Override public void onBackPressed() { if (guide.getVisibility() == View.VISIBLE) guide(false); else super.onBackPressed(); }

    ScrollView guideView() {
        ScrollView page = new ScrollView(this); page.setBackgroundColor(BG); page.setClickable(true);
        LinearLayout col = new LinearLayout(this); col.setOrientation(LinearLayout.VERTICAL); col.setPadding(dp(16), dp(36), dp(16), dp(40));
        col.addView(text("How to use", 28, TEXT));
        TextView intro = text("Shadow Watch finds shadows whose owner you can't see, like someone standing around a corner.", 15, DIM);
        intro.setPadding(0, dp(6), 0, dp(4)); col.addView(intro);
        step(col, "1", BLUE, "Find sunlight", "Go outside when the sun makes sharp shadows on flat ground.");
        step(col, "2", BLUE, "Open Live and hold still", "Point at the ground a few metres ahead and keep the phone steady. Moving the phone hides real movement and can cause false alerts.");
        step(col, "3", BLUE, "Set your camera height", "Tap the small map until \"cam\" matches how high you hold the phone. Chest height is about 1.4 m.");
        step(col, "4", BLUE, "Or check a photo", "Open Photo and choose a picture. The bars show what each hidden thing may be.");
        TextView means = text("What you see", 20, TEXT); means.setPadding(0, dp(24), 0, 0); col.addView(means);
        step(col, "", BLUE, "Blue", "A normal shadow. Its owner is in view.");
        step(col, "", CORAL, "Coral", "The owner is cut off or hidden.");
        step(col, "!", CORAL, "\"Hidden mover\"", "A shadow is moving but nothing next to it is. It also says how soon it may cross in front of you.");
        step(col, "○", CARD, "Map", "You are the dot at the bottom. A ring is where the owner stands, dashed if hidden. An arrow shows where a shadow will be in 1 second.");
        step(col, "?", CARD, "\"Can't help here\"", "Too dark, too much glare, or no clear sun. Try another angle or a sunnier place.");
        TextView safe = text("Not a safety device. It misses people and makes mistakes. Never rely on it in traffic.", 14, CORAL);
        safe.setPadding(dp(4), dp(20), dp(4), 0); col.addView(safe);
        TextView more = text("Extras: hold the map to stream to a computer. Hold the message at the top to switch to the smaller model. Photos never leave your phone.", 13, DIM);
        more.setPadding(dp(4), dp(12), dp(4), 0); col.addView(more);
        TextView ok = text("Got it", 15, BG); ok.setGravity(Gravity.CENTER); ok.setPadding(0, dp(14), 0, dp(14));
        ok.setBackground(round(TEXT, dp(24))); ok.setOnClickListener(v -> guide(false));
        LinearLayout.LayoutParams op = new LinearLayout.LayoutParams(-1, -2); op.topMargin = dp(20); col.addView(ok, op);
        page.addView(col);
        return page;
    }

    void step(LinearLayout into, String mark, int color, String title, String body) {
        LinearLayout row = new LinearLayout(this); row.setBackground(round(CARD, dp(18))); row.setPadding(dp(16), dp(14), dp(16), dp(14));
        TextView m = text(mark, 15, color == CARD ? TEXT : BG); m.setGravity(Gravity.CENTER);
        m.setBackground(round(color == CARD ? 0xFF24272E : color, dp(14)));
        row.addView(m, new LinearLayout.LayoutParams(dp(28), dp(28)));
        LinearLayout words = new LinearLayout(this); words.setOrientation(LinearLayout.VERTICAL); words.setPadding(dp(14), 0, 0, 0);
        words.addView(text(title, 16, TEXT));
        TextView b = text(body, 14, DIM); b.setPadding(0, dp(3), 0, 0); words.addView(b);
        row.addView(words, new LinearLayout.LayoutParams(0, -2, 1));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2); lp.topMargin = dp(10); into.addView(row, lp);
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
        if (!live || camera != null || !preview.isAvailable() || guide.getVisibility() == View.VISIBLE) return;
        if (!askedPermissions && (!granted(Manifest.permission.CAMERA) || !granted(Manifest.permission.ACCESS_COARSE_LOCATION))) {
            askedPermissions = true;  // location is optional: it only gives the sun's position
            requestPermissions(new String[]{Manifest.permission.CAMERA, Manifest.permission.ACCESS_COARSE_LOCATION}, 0); return;
        }
        if (!granted(Manifest.permission.CAMERA)) { pill("Camera permission is needed for Live", CORAL); return; }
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
            CameraCharacteristics cc = cm.getCameraCharacteristics(id);
            float[] focal = cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
            android.util.SizeF chip = cc.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE);
            if (focal != null && focal.length > 0 && chip != null) {  // sensor is mounted sideways in a portrait phone
                liveFx = focal[0] / chip.getHeight(); liveFy = focal[0] / chip.getWidth();
            }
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
        requestLocation();
        startCamera();
    }

    boolean granted(String permission) { return checkSelfPermission(permission) == PackageManager.PERMISSION_GRANTED; }

    // ---------- where the phone is and how it is held ----------
    void requestLocation() {
        if (!granted(Manifest.permission.ACCESS_COARSE_LOCATION)) return;
        LocationManager lm = getSystemService(LocationManager.class);
        for (String provider : lm.getProviders(true)) {
            try {
                Location last = lm.getLastKnownLocation(provider);
                if (last != null && (location == null || last.getTime() > location.getTime())) location = last;
                // a cached fix may be from another city, so always ask for a fresh one too
                if (!provider.equals(LocationManager.PASSIVE_PROVIDER)) lm.requestSingleUpdate(provider, new LocationListener() {
                    public void onLocationChanged(Location l) { location = l; }
                    public void onStatusChanged(String p, int status, android.os.Bundle extras) {}
                    public void onProviderEnabled(String p) {}
                    public void onProviderDisabled(String p) {}
                }, getMainLooper());
            } catch (SecurityException ignored) {}  // this provider needs precise location
        }
    }

    @Override public void onSensorChanged(SensorEvent e) {
        float[] r = new float[9];
        SensorManager.getRotationMatrixFromVector(r, e.values);
        rotation = r;
    }
    @Override public void onAccuracyChanged(Sensor sensor, int accuracy) {}

    static double declination(Location l) {
        return new GeomagneticField((float) l.getLatitude(), (float) l.getLongitude(), 0, System.currentTimeMillis()).getDeclination();
    }

    // ---------- optional stream to a computer (ros2/shadow_bridge.py turns it into ROS 2 messages) ----------
    void askStream() {
        SharedPreferences prefs = getSharedPreferences("shadow", MODE_PRIVATE);
        EditText field = new EditText(this); field.setHint("192.168.1.20:5005"); field.setText(prefs.getString("stream", ""));
        new AlertDialog.Builder(this).setTitle("Stream detections")
                .setMessage("Send each frame's tracks as JSON over UDP to this computer on your network. Leave empty to turn off.")
                .setView(field)
                .setPositiveButton("Save", (dlg, w) -> { prefs.edit().putString("stream", field.getText().toString().trim()).apply(); openStream(); })
                .setNegativeButton("Cancel", null).show();
    }

    void openStream() {
        String target = getSharedPreferences("shadow", MODE_PRIVATE).getString("stream", "");
        worker.execute(() -> {
            try {
                streamHost = null;
                if (target.isEmpty()) return;
                int colon = target.lastIndexOf(':');
                streamPort = Integer.parseInt(target.substring(colon + 1));
                streamHost = InetAddress.getByName(target.substring(0, colon));
                if (socket == null) socket = new DatagramSocket();
            } catch (Exception e) { streamHost = null; runOnUiThread(() -> pill("Stream address not valid: " + target, CORAL)); }
        });
    }

    /**
     * One datagram per frame. Map frame: metres, x to the right of the camera, y ahead, z up, camera at the origin.
     * Schema documented in ros2/README.md; tools/Replay.java writes the same lines.
     */
    void stream(String quiet, double heading, double camHeight, List<GroundMap.Mark> marks, List<GroundMap.Arrow> arrows) {
        if (streamHost == null || socket == null) return;
        StringBuilder j = new StringBuilder(String.format(Locale.US,
                "{\"t\":%d,\"source\":\"phone\",\"heading_deg\":%s,\"camera_height_m\":%.2f,\"quiet\":%s,\"tracks\":[",
                System.currentTimeMillis(), Double.isNaN(heading) ? "null" : String.format(Locale.US, "%.1f", heading), camHeight,
                quiet == null ? "null" : "\"" + quiet + "\""));
        for (int i = 0; i < arrows.size(); i++) {
            GroundMap.Arrow a = arrows.get(i);
            j.append(i == 0 ? "" : ",").append(String.format(Locale.US,
                    "{\"x\":%.2f,\"y\":%.2f,\"vx\":%.2f,\"vy\":%.2f,\"hidden\":%b,\"cross_s\":%s}",
                    a.x, a.y, a.vx, a.vy, a.hidden, Double.isNaN(a.cross) ? "null" : String.format(Locale.US, "%.2f", a.cross)));
        }
        byte[] data = j.append("]}").toString().getBytes(java.nio.charset.StandardCharsets.UTF_8);
        try { socket.send(new DatagramPacket(data, data.length, streamHost, streamPort)); } catch (Exception ignored) {}  // best effort, like the frame rate
    }

    /** Ground positions of the first three cast shadows. Attached shadows are not on the ground, so they are skipped. */
    static List<GroundMap.Mark> marks(List<ShadowLogic.Blob> blobs, double fx, double fy, double[] up, double camHeight,
                                      double shadowDir, double sunElevation) {
        List<GroundMap.Mark> out = new ArrayList<>();
        for (int i = 0; i < blobs.size() && out.size() < 3; i++) {
            ShadowLogic.Blob b = blobs.get(i);
            if (b.cast < .4f) continue;
            Geo.Spot s = Geo.locate(b.cells, N, fx, fy, up, camHeight, shadowDir, sunElevation);
            if (s != null) out.add(new GroundMap.Mark(s, (char) ('A' + i), b.hidden > .5f));
        }
        return out;
    }

    /** One frame: grab a small bitmap on the UI thread, infer on the worker, draw, repeat. */
    void tick() {
        if (!running || !live) return;
        if (session == null) { preview.postDelayed(this::tick, 200); return; }
        Bitmap frame = preview.getBitmap(S * 3 / 4, S);
        worker.execute(() -> {
            try {
                long t0 = System.nanoTime();
                OrtSession model = session;
                float[] prob = infer(frame, model); int[] gray = gray(frame);
                double ms = (System.nanoTime() - t0) / 1e6;
                msPerFrame = msPerFrame == 0 ? ms : .9 * msPerFrame + .1 * ms;
                List<ShadowLogic.Blob> blobs = ShadowLogic.analyse(prob, gray, prevGray);
                prevGray = gray;
                float[] r = rotation; Location l = location; double camHeight = HEIGHTS[heightIndex];
                double dir = Double.NaN, elevation = Double.NaN, heading = Double.NaN;
                String sunText = "no location";
                if (r != null) {
                    heading = Geo.headingFromRotation(r);
                    if (l != null) {
                        heading += declination(l);  // true north, so it matches the sun
                        double[] sun = Geo.sun(System.currentTimeMillis(), l.getLatitude(), l.getLongitude());
                        elevation = sun[0];
                        sunText = elevation < Geo.MIN_SUN ? "sun too low" : "sun " + Math.round(elevation) + "\u00b0";
                        dir = sun[1] + 180 - heading;
                    }
                }
                String quiet = ShadowLogic.quiet(prob, gray, elevation);
                boolean hit = false;
                if (quiet == null) for (ShadowLogic.Blob b : blobs) hit |= b.hiddenMover();
                boolean alert = debounce.push(hit);
                Bitmap ov = overlayBitmap(prob, blobs);
                List<GroundMap.Mark> marks = new ArrayList<>();
                List<GroundMap.Arrow> arrows = new ArrayList<>();
                List<Tracker.Track> tracks = new ArrayList<>();
                double h = Math.toRadians(heading);
                if (r != null && quiet == null) {
                    marks = marks(blobs, liveFx, liveFy, Geo.upFromRotation(r), camHeight, dir, Double.isNaN(elevation) ? 0 : elevation);
                    // world frame: x east, y north, phone at the origin; turning the phone does not move the shadows
                    double[] wx = new double[marks.size()], wy = new double[marks.size()]; boolean[] hid = new boolean[marks.size()];
                    for (int i = 0; i < marks.size(); i++) {
                        Geo.Spot sp = marks.get(i).spot;
                        double mx = Double.isNaN(sp.footX) ? sp.cx : sp.footX, my = Double.isNaN(sp.footX) ? sp.cy : sp.footY;
                        wx[i] = mx * Math.cos(h) + my * Math.sin(h); wy[i] = -mx * Math.sin(h) + my * Math.cos(h); hid[i] = marks.get(i).hidden;
                    }
                    for (Tracker.Track t : tracker.update(System.currentTimeMillis(), wx, wy, hid)) {
                        if (!t.confirmed()) continue;
                        tracks.add(t);
                        double cross = Tracker.crossTime(t, 0, 0, h, PATH_HALF_WIDTH);
                        arrows.add(new GroundMap.Arrow(t.x * Math.cos(h) - t.y * Math.sin(h), t.x * Math.sin(h) + t.y * Math.cos(h),
                                t.vx * Math.cos(h) - t.vy * Math.sin(h), t.vx * Math.sin(h) + t.vy * Math.cos(h), t.hidden, cross));
                    }
                }
                double soonest = Double.NaN;  // first hidden mover to cross the path
                for (GroundMap.Arrow ar : arrows) if (ar.hidden && !(ar.cross >= soonest)) soonest = ar.cross;
                String caption = quiet != null ? quiet : r == null ? "No motion sensor" : "cam " + camHeight + " m \u00b7 " + sunText;
                caption += String.format(Locale.US, " \u00b7 %.0f ms%s", msPerFrame, model == shadowInt8 ? " int8" : "");
                stream(quiet, heading, camHeight, marks, arrows);
                final List<GroundMap.Mark> shownMarks = marks; final List<GroundMap.Arrow> shownArrows = arrows;
                final String shownCaption = caption; final double cross = soonest;
                runOnUiThread(() -> {
                    if (!running) return;
                    BitmapDrawable d = new BitmapDrawable(getResources(), ov); d.setFilterBitmap(true); overlay.setImageDrawable(d);
                    liveMap.show(shownMarks, shownArrows, shownCaption, liveFx);
                    String near = !shownMarks.isEmpty() && shownMarks.get(0).hidden
                            ? " \u00b7 " + Math.max(1, Math.round(shownMarks.get(0).spot.distance)) + " m" : "";
                    if (quiet != null) pill("Can't help here: " + quiet.toLowerCase(Locale.US), CARD);
                    else if (alert) pill(cross == 0 ? "Hidden mover" + near + " · in your path" : !Double.isNaN(cross)
                            ? String.format(Locale.US, "Hidden mover%s \u00b7 crosses your path in ~%.1f s", near, cross)
                            : "Hidden mover" + (near.isEmpty() ? " \u2014 a shadow moves with no one in view" : near), CORAL);
                    else if (blobs.isEmpty()) pill("No shadows in view", CARD);
                    else pill(blobs.size() + (blobs.size() == 1 ? " shadow" : " shadows")
                            + (blobs.get(0).hidden > .5f ? " \u00b7 caster not in view" : " \u00b7 casters in view"), CARD);  // sorted by hidden
                    preview.post(this::tick);
                });
            } catch (Exception e) { runOnUiThread(() -> pill("Inference error: " + e.getMessage(), CORAL)); }
        });
    }

    @Override protected void onResume() {
        super.onResume();
        SensorManager sm = getSystemService(SensorManager.class);
        Sensor s = sm.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR);
        if (s != null) sm.registerListener(this, s, SensorManager.SENSOR_DELAY_UI);
        requestLocation();
        openStream();
        if (live) startCamera();
    }
    @Override protected void onPause() { getSystemService(SensorManager.class).unregisterListener(this); stopCamera(); super.onPause(); }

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
                double sunEl = Double.NaN;
                if (photoTime > 0 && !Double.isNaN(photoLat)) sunEl = Geo.sun(photoTime, photoLat, photoLon)[0];
                photoQuiet = ShadowLogic.quiet(prob, gray(img), sunEl);
                for (int i = 0; i < Math.min(4, blobs.size()); i++) blobs.get(i).kind = caster(img, blobs.get(i));
                Bitmap shown = img.copy(Bitmap.Config.ARGB_8888, true);
                Canvas c = new Canvas(shown);
                c.drawBitmap(overlayBitmap(prob, blobs), null, new Rect(0, 0, shown.getWidth(), shown.getHeight()), new Paint(Paint.FILTER_BITMAP_FLAG));
                labels(c, blobs, shown.getWidth(), shown.getHeight());
                runOnUiThread(() -> {
                    photoBase = shown; sunPairs.clear(); tipTap = null; marking = false;
                    photo.setScaleType(ImageView.ScaleType.FIT_CENTER); photo.setMinimumHeight(0); photo.setImageBitmap(shown); report(prob, blobs);
                });
            } catch (Exception e) { runOnUiThread(() -> pill("Could not read that image", CORAL)); }
        });
    }

    void report(float[] prob, List<ShadowLogic.Blob> blobs) {
        results.removeAllViews();
        int cover = 0; for (int i = 0; i < N * N; i++) if (prob[i] > .5f) cover++;
        ShadowLogic.Blob top = blobs.isEmpty() ? null : blobs.get(0);
        boolean hidden = top != null && top.hidden > .5f;
        if (photoQuiet != null) pill("Can't trust these shadows: " + photoQuiet.toLowerCase(Locale.US), CARD);
        else pill(top == null ? "No shadows found" : hidden ? "Shadow A has no visible caster" : "Every shadow has a visible caster", hidden ? CORAL : top == null ? CARD : OK);

        LinearLayout sum = new LinearLayout(this); sum.setPadding(0, dp(20), 0, dp(8));
        sum.addView(stat(Math.round(100f * cover / (N * N)) + "%", "of the image is shadow"), new LinearLayout.LayoutParams(0, -2, 1));
        sum.addView(stat(String.valueOf(blobs.size()), blobs.size() == 1 ? "shadow region" : "shadow regions"), new LinearLayout.LayoutParams(0, -2, 1));
        results.addView(sum);
        addPhotoMap(blobs);
        addSunCheck();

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
            Integer[] order = new Integer[ShadowLogic.KINDS.length];
            for (int k = 0; k < order.length; k++) order[k] = k;
            Arrays.sort(order, (x, y) -> Float.compare(b.kind[y], b.kind[x]));
            // below .5 the first guess was right under half the time on hand-checked shadows, above it 82-90%
            card.addView(text(b.kind[order[0]] < .5f ? "Not sure what casts it. It may be" : "Most likely cast by", 13, DIM));
            for (int k : Arrays.copyOf(order, 4)) card.addView(bar(ShadowLogic.name(b.kind, k), b.kind[k], b.hidden > .5f ? CORAL : BLUE));
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2); lp.topMargin = dp(12);
            results.addView(card, lp);
        }
        TextView note = text("Caster guesses come from a model that reads the shadow alone. Shadows stretch and blur in low light, so treat them as estimates.", 12, DIM);
        note.setPadding(dp(4), dp(16), dp(4), 0); results.addView(note);
        TextView again = text("Choose another photo", 15, TEXT); again.setGravity(Gravity.CENTER); again.setPadding(0, dp(14), 0, dp(14));
        again.setBackground(round(CARD, dp(24))); again.setOnClickListener(v -> pick());
        LinearLayout.LayoutParams ap = new LinearLayout.LayoutParams(-1, -2); ap.topMargin = dp(20); results.addView(again, ap);
    }

    /**
     * A photo carries no tilt or camera height, so those are sliders. Sun height and direction are filled in from the
     * photo's time, place and compass when it has them.
     */
    void addPhotoMap(List<ShadowLogic.Blob> blobs) {
        boolean any = false;
        for (ShadowLogic.Blob b : blobs) any |= b.cast >= .4f;
        if (!any || photo.getDrawable() == null) return;
        double lat = photoLat, lon = photoLon;
        if (Double.isNaN(lat) && location != null) { lat = location.getLatitude(); lon = location.getLongitude(); }
        int[] value = {14, 15, 45, 0};  // height in decimetres, tilt down, sun height, shadow direction (degrees)
        String source = "Sun not known from this photo: set it by eye.";
        if (photoTime > 0 && !Double.isNaN(lat)) {
            double[] sun = Geo.sun(photoTime, lat, lon);
            if (sun[0] >= Geo.MIN_SUN) {
                value[2] = (int) Math.round(Math.min(85, sun[0]));
                source = "Sun height from the photo's time and " + (Double.isNaN(photoLat) ? "your location." : "place.");
                if (!Double.isNaN(photoHeading)) {
                    value[3] = (int) Math.round(((sun[1] + 180 - photoHeading) % 360 + 540) % 360 - 180);
                    source += " Direction from its compass.";
                } else source += " Set the direction by eye.";
            }
        }
        Bitmap shown = ((BitmapDrawable) photo.getDrawable()).getBitmap();
        double f = photoF35 / 43.27 * Math.hypot(shown.getWidth(), shown.getHeight());
        double fx = f / shown.getWidth(), fy = f / shown.getHeight();

        LinearLayout card = new LinearLayout(this); card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(round(CARD, dp(18))); card.setPadding(dp(12), dp(12), dp(12), dp(12));
        card.addView(text("Top-down view", 16, TEXT));
        TextView from = text(source, 12, DIM); from.setPadding(0, dp(2), 0, dp(8)); card.addView(from);
        GroundMap map = new GroundMap(this);
        card.addView(map, new LinearLayout.LayoutParams(-1, dp(260)));
        TextView when = text("", 13, TEXT); when.setPadding(0, dp(12), 0, 0);
        double placeLat = lat, placeLon = lon;
        Runnable draw = () -> {
            map.show(marks(blobs, fx, fy, Geo.upFromTilt(value[1]), value[0] / 10.0, value[3], value[2]),
                    "cam " + value[0] / 10.0 + " m \u00b7 sun " + value[2] + "\u00b0", fx);
            when.setText(timeFromShadows(blobs, fx, fy, Geo.upFromTilt(value[1]), value[0] / 10.0, placeLat, placeLon));
        };
        slider(card, "Camera height", " m", value, 0, 3, 30, 10, draw);
        slider(card, "Camera tilted down", "\u00b0", value, 1, 0, 70, 1, draw);
        slider(card, "Sun height", "\u00b0", value, 2, 8, 85, 1, draw);
        slider(card, "Shadows point (0 = away, 90 = right)", "\u00b0", value, 3, -180, 180, 1, draw);
        TextView how = text("Needs flat ground and sunlight. \u2265 means the shadow is cut off or covered: the caster is at least that tall and stands at the ring or beyond it, toward the sun.", 12, DIM);
        how.setPadding(0, dp(8), 0, 0); card.addView(how);
        card.addView(when);
        draw.run();
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2); lp.topMargin = dp(12);
        results.addView(card, lp);
    }

    /**
     * When could it be? A person's shadow (caster model says Person) of known length on the ground gives the sun's
     * height for a 1.7 m person; the sun's height gives the times of day. Uses the camera height and tilt sliders.
     */
    String timeFromShadows(List<ShadowLogic.Blob> blobs, double fx, double fy, double[] up, double camH, double lat, double lon) {
        int who = -1; Geo.Spot spot = null;
        for (int i = 0; i < Math.min(4, blobs.size()) && who < 0; i++) {
            ShadowLogic.Blob b = blobs.get(i);
            if (b.kind == null || b.kind[0] < .5f || b.cast < .4f) continue;
            Geo.Spot s = Geo.locate(b.cells, N, fx, fy, up, camH, Double.NaN, 0);
            if (s != null && !s.clipped) { who = i; spot = s; }
        }
        String head = "Time from shadows\n";
        if (who < 0) return head + "Needs a person's shadow that is fully in the photo.";
        double len = Check.length(spot), el = Check.elevation(Check.PERSON_M, len);
        String out = String.format(Locale.US, "%sShadow %c looks like a person's. It is about %.1f m long, so for someone 1.7 m tall the sun is about %.0f\u00b0 high.",
                head, (char) ('A' + who), len, el);
        if (Double.isNaN(lat)) return out + " Turn on location to turn that into a time.";
        long day = photoTime > 0 ? photoTime : System.currentTimeMillis();
        java.util.Calendar cal = java.util.Calendar.getInstance(); cal.setTimeInMillis(day);
        cal.set(java.util.Calendar.HOUR_OF_DAY, 0); cal.set(java.util.Calendar.MINUTE, 0); cal.set(java.util.Calendar.SECOND, 0); cal.set(java.util.Calendar.MILLISECOND, 0);
        SimpleDateFormat hm = new SimpleDateFormat("HH:mm", Locale.US), dm = new SimpleDateFormat("d MMM", Locale.US);
        List<Long> ts = Check.times(cal.getTimeInMillis(), lat, lon, el);
        out += "\nOn " + dm.format(day) + (photoTime > 0 ? " (the photo's date)" : " (today)") + (Double.isNaN(photoLat) ? " where you are" : " where it was taken");
        if (ts.isEmpty()) out += ", the sun never gets that high.";
        else { out += ", it is that high at "; for (int i = 0; i < ts.size(); i++) out += (i > 0 ? " and " : "") + hm.format(ts.get(i)); out += " (phone's time zone)."; }
        if (photoTime > 0) {
            double said = Geo.sun(photoTime, lat, lon)[0];
            out += String.format(Locale.US, "\nThe photo says %s, when the sun was %.0f\u00b0 high. %s", hm.format(photoTime), said,
                    Math.abs(said - el) <= 10 ? "That fits." : "That is " + Math.round(Math.abs(said - el)) + "\u00b0 off: the time, the place, the camera sliders or the 1.7 m guess is wrong.");
        }
        return out + "\nRough: it rests on the camera sliders, flat ground and the 1.7 m guess, and has not been checked on real photos.";
    }

    // ---------- one sun: tap a shadow tip, then the object point that casts it ----------
    void addSunCheck() {
        LinearLayout card = new LinearLayout(this); card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(round(CARD, dp(18))); card.setPadding(dp(18), dp(16), dp(18), dp(16));
        card.addView(text("Were these shadows made by one sun?", 16, TEXT));
        TextView how = text("Tap the tip of a shadow on the photo, then the point of the object that casts that tip. "
                + "Do it for 3 or more shadows. With one sun, all the lines meet at one spot. Edited or generated photos often break this.", 13, DIM);
        how.setPadding(0, dp(6), 0, dp(10)); card.addView(how);
        checkSays = text("", 14, TEXT); card.addView(checkSays);
        LinearLayout row = new LinearLayout(this); row.setPadding(0, dp(12), 0, 0);
        TextView go = text("", 14, BG), undo = text("Undo", 14, TEXT);
        for (TextView t : new TextView[]{go, undo}) { t.setGravity(Gravity.CENTER); t.setPadding(dp(18), dp(10), dp(18), dp(10)); }
        go.setBackground(round(TEXT, dp(20))); undo.setBackground(round(0xFF24272E, dp(20)));
        Runnable label = () -> go.setText(marking ? "Done" : sunPairs.isEmpty() ? "Start marking" : "Mark more");
        go.setOnClickListener(v -> { marking = !marking; tipTap = null; label.run(); drawPairs(); });
        undo.setOnClickListener(v -> { if (tipTap != null) tipTap = null; else if (!sunPairs.isEmpty()) sunPairs.remove(sunPairs.size() - 1); drawPairs(); });
        LinearLayout.LayoutParams gap = new LinearLayout.LayoutParams(-2, -2); gap.leftMargin = dp(10);
        row.addView(go); row.addView(undo, gap); card.addView(row);
        label.run(); drawPairs();
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2); lp.topMargin = dp(12);
        results.addView(card, lp);
    }

    void tap(float vx, float vy) {
        float[] p = {vx, vy}; Matrix inv = new Matrix();
        photo.getImageMatrix().invert(inv); inv.mapPoints(p);
        if (p[0] < 0 || p[1] < 0 || p[0] >= photoBase.getWidth() || p[1] >= photoBase.getHeight()) return;
        if (tipTap == null) tipTap = new double[]{p[0], p[1]};
        else { sunPairs.add(new double[]{tipTap[0], tipTap[1], p[0], p[1]}); tipTap = null; }
        drawPairs();
    }

    /** The photo with each tapped line drawn across it (coral: the odd one), and what the check says. */
    void drawPairs() {
        if (photoBase == null || checkSays == null) return;
        Check.Result r = Check.oneSun(sunPairs, photoBase.getWidth(), photoBase.getHeight());
        Bitmap b = photoBase.copy(Bitmap.Config.ARGB_8888, true); Canvas c = new Canvas(b);
        float w = b.getWidth(), h = b.getHeight(), k = Math.max(w, h);
        Paint line = new Paint(Paint.ANTI_ALIAS_FLAG), dot = new Paint(Paint.ANTI_ALIAS_FLAG);
        line.setStrokeWidth(k / 300f); line.setPathEffect(new DashPathEffect(new float[]{k / 80f, k / 120f}, 0));
        for (int i = 0; i < sunPairs.size(); i++) {
            double[] p = sunPairs.get(i); double dx = p[2] - p[0], dy = p[3] - p[1], l = Math.hypot(dx, dy);
            int col = i == r.odd ? CORAL : TEXT; line.setColor(col); dot.setColor(col);
            if (l > 0) c.drawLine((float) (p[0] - dx / l * 3 * k), (float) (p[1] - dy / l * 3 * k), (float) (p[0] + dx / l * 3 * k), (float) (p[1] + dy / l * 3 * k), line);
            c.drawCircle((float) p[0], (float) p[1], k / 90f, dot); c.drawCircle((float) p[2], (float) p[3], k / 140f, dot);
        }
        if (tipTap != null) { dot.setColor(OK); c.drawCircle((float) tipTap[0], (float) tipTap[1], k / 90f, dot); }
        if (r.spot != null && Math.abs(r.spot[2]) > 1e-9) {  // the shared spot, if it falls on the photo
            float sx = (float) (r.spot[0] / r.spot[2] * k / 2 + w / 2), sy = (float) (r.spot[1] / r.spot[2] * k / 2 + h / 2);
            if (sx > 0 && sy > 0 && sx < w && sy < h) { dot.setColor(r.agree() ? OK : CORAL); c.drawCircle(sx, sy, k / 60f, dot); }
        }
        photo.setImageBitmap(b);
        int n = sunPairs.size();
        String next = !marking ? "" : tipTap == null ? "\nNow tap the tip of a shadow." : "\nNow tap the point of the object that casts that tip.";
        if (n < 3) checkSays.setText((n == 0 ? "No shadows marked." : n + (n == 1 ? " shadow" : " shadows") + " marked. Needs at least 3.") + next);
        else if (r.agree()) { checkSays.setTextColor(OK); checkSays.setText("The " + n + " lines meet at one spot: these shadows fit one sun. That does not prove the photo is real." + next); return; }
        else checkSays.setText((r.odd >= 0 ? "Line " + (r.odd + 1) + " (coral) misses where the others meet. Its shadow does not fit the same sun: it may be edited, or tapped at the wrong spot."
                : "The lines do not meet at one spot. One sun can't make these shadows, unless a tap is off or the ground isn't flat. Mark a 4th shadow to find the odd one.") + next);
        checkSays.setTextColor(n < 3 ? TEXT : CORAL);
    }

    void slider(LinearLayout into, String name, String unit, int[] value, int i, int min, int max, int divide, Runnable changed) {
        TextView label = text("", 13, DIM); label.setPadding(0, dp(10), 0, 0);
        Runnable say = () -> label.setText(name + ": " + (divide == 1 ? String.valueOf(value[i]) : String.valueOf(value[i] / (double) divide)) + unit);
        SeekBar bar = new SeekBar(this); bar.setMax(max - min); bar.setProgress(value[i] - min); bar.setContentDescription(name);
        bar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            public void onProgressChanged(SeekBar s, int progress, boolean byUser) { value[i] = min + progress; say.run(); changed.run(); }
            public void onStartTrackingTouch(SeekBar s) {}
            public void onStopTrackingTouch(SeekBar s) {}
        });
        say.run();
        into.addView(label); into.addView(bar);
    }

    /** Time, place, compass and lens from the photo; every one may be missing (pickers often strip the place). */
    void readPose(ExifInterface exif) {
        photoTime = 0; photoLat = photoLon = photoHeading = Double.NaN;
        int f35 = exif.getAttributeInt(ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, 0);
        photoF35 = f35 > 0 ? f35 : 26;  // a typical phone main camera
        float[] place = new float[2];
        if (exif.getLatLong(place) && (place[0] != 0 || place[1] != 0)) { photoLat = place[0]; photoLon = place[1]; }
        photoHeading = exif.getAttributeDouble(ExifInterface.TAG_GPS_IMG_DIRECTION, Double.NaN);
        String when = exif.getAttribute(ExifInterface.TAG_DATETIME);
        try { if (when != null) photoTime = new SimpleDateFormat("yyyy:MM:dd HH:mm:ss", Locale.US).parse(when).getTime(); }
        catch (java.text.ParseException ignored) {}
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
            ExifInterface exif = new ExifInterface(in);
            readPose(exif);
            int or = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, 1);
            rot = or == 6 ? 90 : or == 3 ? 180 : or == 8 ? 270 : 0;
        }
        if (rot == 0) return b;
        Matrix m = new Matrix(); m.postRotate(rot);
        return Bitmap.createBitmap(b, 0, 0, b.getWidth(), b.getHeight(), m, true);
    }

    // ---------- model ----------
    /**
     * Caster model on one shadow: a square crop around it (margin 25%, slid inside the photo) plus its mask,
     * the same input train/caster.py crop() builds. Returns probabilities over ShadowLogic.KINDS, then over the exact names.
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
            FloatBuffer p = ((OnnxTensor) r.get(0)).getFloatBuffer();
            float[] out = new float[p.remaining()]; p.get(out);
            return out;
        }
    }

    float[] infer(Bitmap src) throws Exception { return infer(src, session); }

    float[] infer(Bitmap src, OrtSession model) throws Exception {
        Bitmap b = Bitmap.createScaledBitmap(src, S, S, true);
        int[] px = new int[S * S]; b.getPixels(px, 0, S, 0, 0, S, S);
        FloatBuffer fb = FloatBuffer.allocate(3 * S * S);
        for (int c = 0; c < 3; c++) for (int p : px) fb.put((p >> (16 - 8 * c)) & 255); // RGB planes, 0..255
        fb.rewind();
        try (OnnxTensor t = OnnxTensor.createTensor(env, fb, new long[]{1, 3, S, S});
             OrtSession.Result r = model.run(Collections.singletonMap("img", t))) {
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
