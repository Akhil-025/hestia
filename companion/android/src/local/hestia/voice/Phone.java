package local.hestia.voice;

import android.Manifest;
import android.app.ActivityManager;
import android.app.AppOpsManager;
import android.app.job.JobInfo;
import android.app.job.JobScheduler;
import android.app.usage.NetworkStats;
import android.app.usage.NetworkStatsManager;
import android.app.usage.UsageEvents;
import android.app.usage.UsageStatsManager;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.content.pm.ResolveInfo;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.location.Location;
import android.location.LocationManager;
import android.media.AudioManager;
import android.net.ConnectivityManager;
import android.net.NetworkCapabilities;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Environment;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Process;
import android.os.StatFs;
import android.os.SystemClock;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TimeZone;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/** Collects what this phone measures and sends it to your own computer: how it is doing, and a summary of each day. */
final class Phone {
    static final String STEPS = "steps", SCREEN = "screen", HEALTH = "health", TRAFFIC = "traffic", PLACE = "place";
    static final String[] KINDS = {STEPS, SCREEN, HEALTH, TRAFFIC, PLACE};
    private static final int JOB = 71;
    private static final long DAY = 86400000L;
    private final Context c;
    private final SharedPreferences p;

    Phone(Context c) { this.c = c; p = ListenService.prefs(c); }

    // -- what is allowed ----------------------------------------------------------------------------------------------
    boolean wanted(String kind) { return p.getBoolean("data", true) && p.getBoolean("data_" + kind, true); }

    /** Whether Android lets this app read something; null when this phone doesn't have it. */
    Boolean allowed(String kind) {
        switch (kind) {
            case STEPS:
                if (((SensorManager) c.getSystemService(Context.SENSOR_SERVICE)).getDefaultSensor(Sensor.TYPE_STEP_COUNTER) == null) return null;
                return Build.VERSION.SDK_INT < 29 || has("android.permission.ACTIVITY_RECOGNITION");
            case SCREEN: case TRAFFIC: return usage();
            case HEALTH: return Build.VERSION.SDK_INT < 34 ? null : (Boolean) Health.any(c);
            default: return has(Manifest.permission.ACCESS_COARSE_LOCATION);
        }
    }

    private boolean has(String permission) { return c.checkSelfPermission(permission) == PackageManager.PERMISSION_GRANTED; }

    private boolean usage() {
        int m = ((AppOpsManager) c.getSystemService(Context.APP_OPS_SERVICE)).checkOpNoThrow(AppOpsManager.OPSTR_GET_USAGE_STATS, Process.myUid(), c.getPackageName());
        return m == AppOpsManager.MODE_ALLOWED || m == AppOpsManager.MODE_DEFAULT && has("android.permission.PACKAGE_USAGE_STATS");
    }

    private boolean ready(String kind) { return wanted(kind) && Boolean.TRUE.equals(allowed(kind)); }

    /** Send every quarter of an hour, also after a restart and while the app is closed. Android decides the exact moment. */
    static void schedule(Context c) {
        JobScheduler s = (JobScheduler) c.getSystemService(Context.JOB_SCHEDULER_SERVICE);
        if (ListenService.prefs(c).getString("key", "").isEmpty()) { s.cancel(JOB); return; }
        s.schedule(new JobInfo.Builder(JOB, new ComponentName(c, SyncJob.class)).setPeriodic(15 * 60000L).setRequiredNetworkType(JobInfo.NETWORK_TYPE_ANY).setPersisted(true).build());
    }

    // -- sending ------------------------------------------------------------------------------------------------------
    /** Collect and send. Days that couldn't be sent go with the next one, up to a week back. */
    static synchronized void send(Context app) throws IOException, JSONException {
        Context c = app.getApplicationContext();
        SharedPreferences p = ListenService.prefs(c);
        if (p.getString("key", "").isEmpty()) return;
        Phone me = new Phone(c);
        JSONObject r = me.now();
        long now = System.currentTimeMillis(), sent = p.getLong("sent", 0);
        if (p.getBoolean("data", true)) {
            int back = sent == 0 ? 7 : (int) Math.min(7, Math.max(1, (now - sent) / DAY + 1));
            JSONArray days = new JSONArray();
            if (me.ready(STEPS)) me.count();
            for (int i = back; i >= 0; i--) { JSONObject d = me.day(now, i); if (d.length() > 1) days.put(d); }
            r.put("days", days);
        }
        try {
            new Hub(p.getString("hub", ""), p.getString("key", "")).json("/api/device/report", r.toString(), 30);
            p.edit().putLong("sent", now).remove("unsent").apply();
        } catch (IOException e) {
            p.edit().putString("unsent", e instanceof Hub.Refused ? e.getMessage() : "Hestia couldn't be reached").apply();
            throw e;
        }
    }

    // -- how the phone is doing ---------------------------------------------------------------------------------------
    private JSONObject now() throws JSONException {
        JSONObject r = new JSONObject().put("companion", true).put("voice", "android").put("app", "1.4").put("os", "Android " + Build.VERSION.RELEASE).put("model", Build.MANUFACTURER + " " + Build.MODEL).put("patch", Build.VERSION.SECURITY_PATCH);
        JSONArray can = new JSONArray().put("notify").put("say").put("ring").put("open").put("volume").put("sync");
        if (p.getBoolean("safety", false)) can.put("security");
        if (HandsService.me != null) can.put("hands");
        r.put("actions", can);
        Intent b = c.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        if (b != null) {
            r.put("battery", 100 * b.getIntExtra(BatteryManager.EXTRA_LEVEL, 0) / Math.max(1, b.getIntExtra(BatteryManager.EXTRA_SCALE, 100))).put("charging", b.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0 ? 1 : 0);
            int t = b.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0);
            if (t > 0) r.put("temperature", t / 10.0);
        }
        StatFs f = new StatFs(Environment.getDataDirectory().getPath());
        r.put("disk_free_gb", tenth(f.getAvailableBytes() / 1e9)).put("disk_total_gb", tenth(f.getTotalBytes() / 1e9));
        ActivityManager.MemoryInfo mem = new ActivityManager.MemoryInfo();
        ((ActivityManager) c.getSystemService(Context.ACTIVITY_SERVICE)).getMemoryInfo(mem);
        r.put("ram_gb", tenth(mem.totalMem / 1e9)).put("memory_used", Math.round(100.0 * (mem.totalMem - mem.availMem) / mem.totalMem));
        r.put("uptime_hours", tenth(SystemClock.elapsedRealtime() / 3.6e6));
        ConnectivityManager net = (ConnectivityManager) c.getSystemService(Context.CONNECTIVITY_SERVICE);
        NetworkCapabilities n = net.getNetworkCapabilities(net.getActiveNetwork());
        if (n != null) r.put("network", (n.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) ? "Wi-Fi" : n.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) ? "Mobile data" : "Other network") + (n.hasTransport(NetworkCapabilities.TRANSPORT_VPN) ? " with VPN" : ""));
        int ring = ((AudioManager) c.getSystemService(Context.AUDIO_SERVICE)).getRingerMode();
        r.put("ringer", ring == AudioManager.RINGER_MODE_SILENT ? "silent" : ring == AudioManager.RINGER_MODE_VIBRATE ? "vibrate" : "on");
        JSONArray gives = new JSONArray(), lacks = new JSONArray();
        for (String k : KINDS) if (wanted(k)) { Boolean ok = allowed(k); if (ok != null) (ok ? gives : lacks).put(k); }
        r.put("sharing", gives).put("missing", lacks);
        if (ready(PLACE)) place(r);
        return r;
    }

    private static double tenth(double x) { return Math.round(x * 10) / 10.0; }

    private void place(JSONObject r) throws JSONException {
        LocationManager m = (LocationManager) c.getSystemService(Context.LOCATION_SERVICE);
        Location best = null;
        try {
            for (String s : m.getProviders(true)) { Location l = m.getLastKnownLocation(s); if (l != null && (best == null || l.getTime() > best.getTime())) best = l; }
        } catch (SecurityException e) { return; }
        if (best != null && System.currentTimeMillis() - best.getTime() < 2 * 3600000L) r.put("location", new JSONObject().put("lat", best.getLatitude()).put("lon", best.getLongitude()).put("accuracy", Math.round(best.getAccuracy())));
    }

    // -- a day --------------------------------------------------------------------------------------------------------
    private JSONObject day(long now, int back) throws JSONException {
        TimeZone z = TimeZone.getDefault();
        long from = Tally.midnight(now, z, -back), to = Math.min(now, Tally.midnight(now, z, 1 - back));
        JSONObject d = new JSONObject().put("day", Tally.day(from, z));
        if (Build.VERSION.SDK_INT >= 34 && ready(HEALTH)) new Health(c).day(java.time.LocalDate.parse(d.getString("day")), d);
        if (ready(STEPS)) {                                                       // a watch and the phone may both count: the higher one is right
            int mine = (int) Math.round(kept().optDouble(d.getString("day"), 0));
            if (mine > d.optDouble("steps", 0)) d.put("steps", mine);
        }
        if (ready(SCREEN)) screen(d, from, to);
        if (ready(TRAFFIC)) { traffic(d, "mobile_mb", ConnectivityManager.TYPE_MOBILE, from, to); traffic(d, "wifi_mb", ConnectivityManager.TYPE_WIFI, from, to); }
        return d;
    }

    private JSONObject kept() { try { return new JSONObject(p.getString("steps", "{}")); } catch (JSONException e) { return new JSONObject(); } }

    /** Ask the step sensor, which counts from the moment the phone was switched on, and add what is new to its day. */
    private void count() throws JSONException {
        final SensorManager m = (SensorManager) c.getSystemService(Context.SENSOR_SERVICE);
        final long[] got = {-1};
        final CountDownLatch done = new CountDownLatch(1);
        HandlerThread t = new HandlerThread("hestia-steps");
        t.start();
        SensorEventListener l = new SensorEventListener() {
            @Override public void onSensorChanged(SensorEvent e) { got[0] = (long) e.values[0]; done.countDown(); }
            @Override public void onAccuracyChanged(Sensor s, int a) { }
        };
        try {
            if (!m.registerListener(l, m.getDefaultSensor(Sensor.TYPE_STEP_COUNTER), SensorManager.SENSOR_DELAY_FASTEST, new Handler(t.getLooper()))) return;
            done.await(4, TimeUnit.SECONDS);
        } catch (InterruptedException e) { Thread.currentThread().interrupt(); } finally { m.unregisterListener(l); t.quitSafely(); }
        if (got[0] < 0) return;
        long now = System.currentTimeMillis();
        JSONObject k = kept();
        Map<String, Double> days = new HashMap<>();
        for (Iterator<String> i = k.keys(); i.hasNext(); ) { String d = i.next(); days.put(d, k.getDouble(d)); }
        Tally.steps(days, p.getLong("steps_last", 0), p.getLong("steps_at", 0), got[0], now, now - SystemClock.elapsedRealtime(), TimeZone.getDefault());
        String old = Tally.day(now - 9 * DAY, TimeZone.getDefault());
        JSONObject keep = new JSONObject();
        for (Map.Entry<String, Double> e : days.entrySet()) if (e.getKey().compareTo(old) > 0) keep.put(e.getKey(), e.getValue());
        p.edit().putString("steps", keep.toString()).putLong("steps_last", got[0]).putLong("steps_at", now).apply();
    }

    private void screen(JSONObject d, long from, long to) throws JSONException {
        UsageEvents e = ((UsageStatsManager) c.getSystemService(Context.USAGE_STATS_SERVICE)).queryEvents(from - 3 * 3600000L, to);
        List<Tally.Event> all = new ArrayList<>();
        boolean inside = false;
        while (e != null && e.hasNextEvent()) {
            UsageEvents.Event x = new UsageEvents.Event();
            e.getNextEvent(x);
            all.add(new Tally.Event(x.getEventType(), x.getTimeStamp(), x.getPackageName(), x.getClassName()));
            inside |= x.getTimeStamp() >= from;
        }
        if (!inside) return;                                                     // Android keeps these only for some days; unknown isn't zero
        PackageManager pm = c.getPackageManager();
        Set<String> out = new HashSet<>();
        for (ResolveInfo i : pm.queryIntentActivities(new Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_HOME), 0)) if (!"com.android.settings".equals(i.activityInfo.packageName)) out.add(i.activityInfo.packageName);
        out.add("com.android.systemui");
        Tally.Screen s = Tally.screen(all, from, to, out);
        JSONArray apps = new JSONArray();
        for (Map.Entry<String, long[]> a : s.apps.entrySet()) {
            if (a.getValue()[0] < 5000) continue;
            String name = a.getKey();
            try { name = String.valueOf(pm.getApplicationLabel(pm.getApplicationInfo(name, 0))); } catch (PackageManager.NameNotFoundException x) { /* removed since; its technical name stays */ }
            apps.put(new JSONObject().put("id", a.getKey()).put("name", name).put("minutes", tenth(a.getValue()[0] / 60000.0)).put("opened", a.getValue()[1]));
        }
        d.put("screen_minutes", tenth(s.on / 60000.0)).put("unlocks", s.unlocks).put("apps", apps);
    }

    @SuppressWarnings("deprecation")
    private void traffic(JSONObject d, String name, int type, long from, long to) throws JSONException {
        try {
            NetworkStats.Bucket b = ((NetworkStatsManager) c.getSystemService(Context.NETWORK_STATS_SERVICE)).querySummaryForDevice(type, null, from, to);
            if (b != null) d.put(name, tenth((b.getRxBytes() + b.getTxBytes()) / 1e6));
        } catch (Exception e) { /* some phones don't tell */ }
    }
}
