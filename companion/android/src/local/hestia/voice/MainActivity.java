package local.hestia.voice;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.PowerManager;
import android.provider.Settings;
import android.text.InputType;
import android.view.View;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;

/** Connects the phone, asks for what it needs, and switches listening on and off. */
public final class MainActivity extends Activity {
    private static final int INK = Color.rgb(31, 59, 61), SOFT = Color.rgb(107, 91, 71), DEEP = Color.rgb(47, 95, 102);
    private final Handler h = new Handler();
    private LinearLayout page;
    private TextView status;
    private EditText hub, code;
    private String said = "";

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        ScrollView s = new ScrollView(this);
        s.addView(page);
        setContentView(s);
        s.setOnApplyWindowInsetsListener(new View.OnApplyWindowInsetsListener() { @Override public WindowInsets onApplyWindowInsets(View v, WindowInsets i) { page.setPadding(dp(24), dp(28) + i.getSystemWindowInsetTop(), dp(24), dp(28) + i.getSystemWindowInsetBottom()); return i; } });
        page.setPadding(dp(24), dp(40), dp(24), dp(28));
        link(getIntent());
    }

    @Override protected void onNewIntent(Intent i) { super.onNewIntent(i); link(i); draw(); }

    @Override protected void onResume() { super.onResume(); draw(); h.post(tick); if (!prefs().getString("key", "").isEmpty()) { Phone.schedule(this); send(false); } }

    @Override protected void onPause() { super.onPause(); h.removeCallbacks(tick); }

    private final Runnable tick = new Runnable() {
        @Override public void run() { if (status != null) status.setText(ListenService.running ? ListenService.state : "Not listening"); h.postDelayed(this, 700); }
    };

    private SharedPreferences prefs() { return ListenService.prefs(this); }

    private String linkHub = "", linkCode = "";

    /** The "Connect this phone" button on Hestia's page opens the app with the address and a code. You still press Connect. */
    private void link(Intent i) {
        Uri u = i == null ? null : i.getData();
        if (u == null || !"hestia".equals(u.getScheme()) || !u.isHierarchical()) return;
        linkHub = String.valueOf(u.getQueryParameter("hub"));
        linkCode = String.valueOf(u.getQueryParameter("code"));
        if (!prefs().getString("key", "").isEmpty()) said = "This phone is connected already. To connect it to " + linkHub + ", press Disconnect first.";
        i.setData(null);
    }

    private void draw() {
        page.removeAllViews();
        status = null;
        text("Hestia", 32, INK, true);
        if (prefs().getString("key", "").isEmpty()) connect(); else ready();
        if (!said.isEmpty()) text(said, 15, Color.rgb(166, 63, 40), false);
    }

    private void connect() {
        text("Connect this phone. On Hestia's Devices page choose \"Hey Hestia on a phone\"; it shows the address and a code.", 16, SOFT, false);
        hub = field("Address", linkHub.isEmpty() ? prefs().getString("hub", "") : linkHub, InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        code = field("Code", linkCode, InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        button("Connect", true, new View.OnClickListener() { @Override public void onClick(View v) {
            String a = hub.getText().toString(), c = code.getText().toString();
            if (a.trim().isEmpty() || c.trim().isEmpty()) { said = "Fill in both."; draw(); return; }
            v.setEnabled(false);
            linkHub = a;
            linkCode = c;
            new Thread(new Runnable() { @Override public void run() { join(a, c); } }).start();
        } });
    }

    private void join(String address, String c) {
        String problem = "";
        try {
            Hub n = new Hub(address, "");
            JSONObject r = new JSONObject(n.json("/api/devices/join", new JSONObject().put("code", c).put("name", Build.MODEL).put("kind", "phone").put("platform", "Android").toString(), 20));
            String k = r.optString("key");
            if (k.isEmpty()) problem = "That code is for a browser. Use \"Hey Hestia on a phone\" on the Devices page.";
            else if (!"ask".equals(r.optString("scope"))) problem = "That code doesn't let the phone ask questions. Use \"Hey Hestia on a phone\" on the Devices page.";
            else {
                prefs().edit().putString("hub", n.address).putString("key", k).remove("sent").apply();
                Phone.schedule(this);
                Phone.send(this);
            }
        } catch (Hub.Refused e) { problem = e.getMessage(); } catch (Exception e) { problem = "Hestia can't be reached at that address. Is this phone on the same Wi-Fi, or is Tailscale on?"; }
        String p = problem;
        runOnUiThread(new Runnable() { @Override public void run() { said = p; if (p.isEmpty()) { linkHub = linkCode = ""; ask(); } draw(); } });
    }

    private void ready() {
        boolean on = prefs().getBoolean("on", false) && ListenService.running;
        status = text(on ? ListenService.state : "Not listening", 20, DEEP, true);
        text("Say \"Hey Hestia\" and what you want in one breath: \"Hey Hestia, call Mom\", \"Hey Hestia, turn off the bedroom light\". After an answer you can go on for a few seconds without the words.", 15, SOFT, false);
        button(on ? "Stop listening" : "Start listening", !on, new View.OnClickListener() { @Override public void onClick(View v) {
            if (on) ListenService.start(MainActivity.this, ListenService.STOP);
            else if (!has(Manifest.permission.RECORD_AUDIO)) { ask(); return; }
            else { prefs().edit().putBoolean("on", true).apply(); ListenService.start(MainActivity.this, null); }
            said = "";
            h.postDelayed(new Runnable() { @Override public void run() { draw(); } }, 600);
        } });
        List<String> no = missing();
        if (!no.isEmpty()) { text("Some things aren't allowed yet, such as calls, texts or contacts.", 15, SOFT, false); button("Allow", false, new View.OnClickListener() { @Override public void onClick(View v) { ask(); } }); }
        if (Build.VERSION.SDK_INT >= 33 && (!has(Manifest.permission.SEND_SMS) || !Settings.canDrawOverlays(this))) {
            text("If Android refuses texts or \"Display over other apps\" (\"App was denied access\"): open the app's settings below, tap the three dots at the top right, choose \"Allow restricted settings\", then come back and allow them. The three dots appear only after it has refused once.", 15, SOFT, false);
            button("Open the app's settings", false, clickDetails());
        }
        if (Build.VERSION.SDK_INT >= 23 && !Settings.canDrawOverlays(this)) {
            text("To open apps while another app is in front, Android wants \"Display over other apps\".", 15, SOFT, false);
            button("Allow opening apps", false, new View.OnClickListener() { @Override public void onClick(View v) { open(new Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:" + getPackageName()))); } });
        }
        if (!((PowerManager) getSystemService(POWER_SERVICE)).isIgnoringBatteryOptimizations(getPackageName())) {
            text("Battery saving would stop the listening after a while.", 15, SOFT, false);
            button("Keep it running", false, new View.OnClickListener() { @Override public void onClick(View v) { open(new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:" + getPackageName()))); } });
        }
        if (Build.MANUFACTURER.toLowerCase(java.util.Locale.ROOT).matches("oneplus|oppo|realme")) {
            text("On this phone also open the app's settings, then Battery usage, and turn on \"Allow background activity\" and \"Allow auto launch\". Otherwise the listening is stopped after a while.", 15, SOFT, false);
            button("Open battery settings", false, clickDetails());
        }
        button("Use the assistant button for Hestia", false, new View.OnClickListener() { @Override public void onClick(View v) { open(new Intent(Settings.ACTION_VOICE_INPUT_SETTINGS)); } });
        boolean hands = HandsService.me != null;
        text("Let Hestia use this phone", 22, INK, true);
        text(hands ? "Hestia can open apps, tap and type for you: \"Hey Hestia, open WhatsApp and tap Asha\". She asks before she sends anything, and keeps out of apps for money and passwords. Tap the bar at the top to stop her."
            : "Then \"Hey Hestia, open YouTube and search for lo-fi\" is done for you, also when you ask from your computer. In the list that opens, choose Hestia and switch it on. If it is grey: the app's settings, the three dots, \"Allow restricted settings\".", 15, SOFT, false);
        button(hands ? "Switch it off" : "Let Hestia use this phone", !hands, new View.OnClickListener() { @Override public void onClick(View v) { open(new Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)); } });
        data();
        check("Read reminders and messages aloud", "aloud", true, null);
        check("Let Hestia check this phone's security", "safety", false, new Runnable() { @Override public void run() { if (ListenService.running) ListenService.start(MainActivity.this, ListenService.TELL); } });
        text("It looks at the screen lock, the last update and which apps have far-reaching rights or didn't come from a store. It changes nothing.", 14, SOFT, false);
        text("While it waits, short pieces of speech nearby go to your own computer (" + prefs().getString("hub", "") + ") to look for the words. It throws the rest away.", 14, SOFT, false);
        button("Disconnect", false, new View.OnClickListener() { @Override public void onClick(View v) {
            ListenService.start(MainActivity.this, ListenService.STOP);
            Hub old = new Hub(prefs().getString("hub", ""), prefs().getString("key", ""));
            new Thread(new Runnable() { @Override public void run() { try { old.json("/api/device/leave", "{}", 10); } catch (Exception e) { /* the Devices page can remove it too */ } } }).start();
            prefs().edit().remove("key").putBoolean("on", false).remove("steps").remove("steps_at").remove("steps_last").apply();
            Phone.schedule(MainActivity.this);
            said = "";
            draw();
        } });
    }

    // -- the phone's data ---------------------------------------------------------------------------------------------
    private boolean sending;

    /** Send now, and show how it went. */
    private void send(final boolean tell) {
        if (sending) return;
        sending = true;
        new Thread(new Runnable() { @Override public void run() {
            String problem = "";
            try { Phone.send(MainActivity.this); } catch (Hub.Refused e) { problem = e.getMessage(); } catch (Exception e) { problem = "Hestia couldn't be reached. It goes with the next one."; }
            final String x = problem;
            runOnUiThread(new Runnable() { @Override public void run() { sending = false; if (tell) said = x; draw(); } });
        } }, "hestia-send").start();
    }

    private void data() {
        text("This phone's data", 22, INK, true);
        text("Goes to your own computer (" + prefs().getString("hub", "") + ") every quarter of an hour, and to nobody else. What you type, read or say to others is never part of it.", 15, SOFT, false);
        check("Send this phone's data", "data", true, new Runnable() { @Override public void run() { draw(); } });
        if (prefs().getBoolean("data", true)) {
            Phone me = new Phone(this);
            kind(me, Phone.STEPS, "Steps", "This phone has no step counter.");
            kind(me, Phone.SCREEN, "Screen time, for each app too", "");
            kind(me, Phone.HEALTH, "Sleep, heart, weight and workouts from Health Connect", "Health Connect needs Android 14.");
            kind(me, Phone.TRAFFIC, "Mobile data and Wi-Fi used", "");
            kind(me, Phone.PLACE, "Where the phone is", "");
        }
        long t = prefs().getLong("sent", 0);
        String no = prefs().getString("unsent", "");
        text((t == 0 ? "Nothing was sent yet." : "Last sent " + android.text.format.DateUtils.getRelativeTimeSpanString(t, System.currentTimeMillis(), 60000) + ".") + (no.isEmpty() ? "" : " " + no + "."), 15, SOFT, false);
        button("Send now", false, new View.OnClickListener() { @Override public void onClick(View v) { v.setEnabled(false); send(true); } });
    }

    private void kind(Phone me, final String k, String label, String none) {
        final Boolean ok = me.allowed(k);
        if (ok == null) { text(label + ": " + none, 14, SOFT, false); return; }
        check(label, "data_" + k, true, new Runnable() { @Override public void run() { draw(); } });
        if (ok || !me.wanted(k)) return;
        if (Phone.TRAFFIC.equals(k)) { text("Comes with the permission for screen time.", 14, SOFT, false); return; }
        if (Phone.SCREEN.equals(k)) text("Android opens a list: choose Hestia and switch it on. If it is grey, open the app's settings below, the three dots, \"Allow restricted settings\".", 14, SOFT, false);
        if (Phone.HEALTH.equals(k)) text("Your watch or health app (OHealth, Google Fit) must share with Health Connect: look for it in that app's settings.", 14, SOFT, false);
        button("Allow", true, new View.OnClickListener() { @Override public void onClick(View v) {
            switch (k) {
                case Phone.STEPS: requestPermissions(new String[] {"android.permission.ACTIVITY_RECOGNITION"}, 2); break;
                case Phone.SCREEN:
                    try { startActivity(new Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS, Uri.parse("package:" + getPackageName()))); } catch (RuntimeException e) { open(new Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS)); }
                    break;
                case Phone.HEALTH: requestPermissions(Health.ALL, 3); break;
                default: requestPermissions(new String[] {Manifest.permission.ACCESS_COARSE_LOCATION, Manifest.permission.ACCESS_FINE_LOCATION, "android.permission.ACCESS_BACKGROUND_LOCATION"}, 4);
            }
        } });
    }

    /** A choice that is kept. */
    private void check(String label, final String key, boolean otherwise, final Runnable then) {
        CheckBox c = new CheckBox(this);
        c.setText(label);
        c.setTextColor(INK);
        c.setTextSize(16);
        c.setMinHeight(dp(52));
        c.setChecked(prefs().getBoolean(key, otherwise));
        c.setOnCheckedChangeListener(new android.widget.CompoundButton.OnCheckedChangeListener() { @Override public void onCheckedChanged(android.widget.CompoundButton v, boolean yes) { prefs().edit().putBoolean(key, yes).apply(); if (then != null) then.run(); } });
        page.addView(c);
    }

    private void open(Intent i) { try { startActivity(i); } catch (RuntimeException e) { said = "This phone has no such page. Look for it in its settings."; draw(); } }

    /** The system's page for this app. */
    private View.OnClickListener clickDetails() {
        return new View.OnClickListener() { @Override public void onClick(View v) { open(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:" + getPackageName()))); } };
    }

    private boolean has(String p) { return checkSelfPermission(p) == PackageManager.PERMISSION_GRANTED; }

    private List<String> missing() {
        List<String> l = new ArrayList<>();
        for (String p : new String[] {Manifest.permission.RECORD_AUDIO, Manifest.permission.CALL_PHONE, Manifest.permission.READ_CONTACTS, Manifest.permission.SEND_SMS}) if (!has(p)) l.add(p);
        return l;
    }

    private void ask() {
        List<String> l = missing();
        if (l.isEmpty()) return;
        if (prefs().getInt("asked", 0) > 2) { open(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:" + getPackageName()))); return; }
        prefs().edit().putInt("asked", prefs().getInt("asked", 0) + 1).apply();
        requestPermissions(l.toArray(new String[0]), 1);
    }

    @Override public void onRequestPermissionsResult(int n, String[] p, int[] r) { if (n > 1) send(false); draw(); }

    // -- plain views -------------------------------------------------------------------------------------------------
    private int dp(int n) { return Math.round(n * getResources().getDisplayMetrics().density); }

    private LinearLayout.LayoutParams wide(int top) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        p.topMargin = dp(top);
        return p;
    }

    private TextView text(String s, int size, int color, boolean big) {
        TextView t = new TextView(this);
        t.setText(s);
        t.setTextSize(size);
        t.setTextColor(color);
        t.setLineSpacing(0, 1.15f);
        if (big) t.setTypeface(Typeface.SERIF);
        page.addView(t, wide(14));
        return t;
    }

    private EditText field(String label, String value, int type) {
        text(label, 14, SOFT, false);
        EditText e = new EditText(this);
        e.setInputType(type);
        e.setSingleLine(true);
        e.setText(value);
        e.setTextColor(INK);
        e.setMinHeight(dp(48));
        e.setContentDescription(label);
        page.addView(e, wide(0));
        return e;
    }

    private void button(String s, boolean strong, View.OnClickListener go) {
        Button b = new Button(this);
        b.setText(s);
        b.setAllCaps(false);
        b.setTextSize(17);
        b.setMinHeight(dp(52));
        b.setTextColor(strong ? Color.WHITE : INK);
        b.setBackgroundTintList(ColorStateList.valueOf(strong ? DEEP : Color.rgb(250, 243, 230)));
        b.setOnClickListener(go);
        page.addView(b, wide(12));
    }
}
