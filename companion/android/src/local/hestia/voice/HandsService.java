package local.hestia.voice;

import android.accessibilityservice.AccessibilityService;
import android.app.KeyguardManager;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * Hestia's hands on this phone: reads what is on the screen, taps, scrolls and types, one small thing at a time, because you asked her for
 * something. What to do and what needs your yes is decided on your computer; what is never touched is decided here (Careful).
 */
public final class HandsService extends AccessibilityService {
    static volatile HandsService me;
    private static final int OVERLAY = 2032, ENTER = 0x01020054, MOST = 260;        // TYPE_ACCESSIBILITY_OVERLAY, accessibilityActionImeEnter

    private final Handler main = new Handler(Looper.getMainLooper());
    private volatile String job = "";
    private volatile boolean stopped;
    private TextView bar;
    private final Runnable hide = new Runnable() { @Override public void run() { away(); } };

    @Override protected void onServiceConnected() {
        me = this;
        if (ListenService.running) ListenService.start(this, ListenService.TELL);       // tell the hub that this works now
    }

    @Override public boolean onUnbind(Intent i) { me = null; away(); return super.onUnbind(i); }

    @Override public void onDestroy() { me = null; super.onDestroy(); }

    @Override public void onAccessibilityEvent(AccessibilityEvent e) { }

    @Override public void onInterrupt() { stopped = true; }

    // -- an errand ----------------------------------------------------------------------------------------------------
    static JSONObject act(JSONObject a) throws Exception {
        HandsService s = me;
        if (s == null) throw new Doer.Cannot("Using this phone's screen isn't allowed yet. Open Hestia's app and tap \"Let Hestia use this phone\"");
        return s.one(a);
    }

    private JSONObject one(JSONObject a) throws Exception {
        String call = a.optString("call"), from = a.optString("job");
        if (!from.equals(job)) { job = from; stopped = false; }
        if (call.equals("end")) { main.post(hide); return new JSONObject(); }
        if (((KeyguardManager) getSystemService(Context.KEYGUARD_SERVICE)).isKeyguardLocked()) throw new Doer.Cannot("The phone is locked. Unlock it and ask me again");
        if (stopped) return new JSONObject().put("stopped", "You tapped stop on the phone, so I stopped.");
        final String tell = a.optString("tell");
        main.post(new Runnable() { @Override public void run() { show(tell); } });
        switch (call) {
            case "read": return read();
            case "window": {
                AccessibilityNodeInfo r = root();
                String id = String.valueOf(r.getPackageName()), want = a.optString("name").toLowerCase(java.util.Locale.ROOT).trim(), have = label(id).toLowerCase(java.util.Locale.ROOT);
                return new JSONObject().put("id", !want.isEmpty() && (have.contains(want) || want.contains(have)) ? id : JSONObject.NULL);
            }
            case "focus": return new JSONObject().put("ok", front(a.optString("window")));
            case "open": case "web": {
                String said = "", what = a.optString("name");
                try {
                    if (call.equals("web")) new Doer(this).web(a.optString("address"));
                    else {
                        String no = Careful.no("", what);
                        if (no != null) throw new Doer.Cannot(no);
                        new Doer(this).run(new JSONObject().put("do", "open").put("app", what));
                    }
                    pause(900);
                } catch (Doer.Cannot e) { said = e.getMessage(); }
                return new JSONObject().put("said", said);
            }
            case "click": tap(a.getInt("x"), a.getInt("y"), "right".equals(a.optString("how"))); break;
            case "type": type(a.optString("text")); break;
            case "press": press(a.optString("keys")); break;
            case "scroll": scroll("up".equals(a.optString("way"))); break;
            default: throw new Doer.Cannot("This phone's Hestia app is older than your Hestia. Install the new one from the Devices page");
        }
        pause(350);                                                                // let the screen follow
        return stopped ? new JSONObject().put("stopped", "You tapped stop on the phone, so I stopped.") : new JSONObject();
    }

    private static void pause(long ms) { try { Thread.sleep(ms); } catch (InterruptedException e) { Thread.currentThread().interrupt(); } }

    // -- seeing -------------------------------------------------------------------------------------------------------
    /** The window in front, unless it belongs to an app that is left alone. */
    private AccessibilityNodeInfo root() throws Doer.Cannot {
        for (int i = 0; i < 12; i++) {
            AccessibilityNodeInfo r = getRootInActiveWindow();
            if (r != null && r.getPackageName() != null && !getPackageName().contentEquals(r.getPackageName())) {
                String id = r.getPackageName().toString(), no = Careful.no(id, label(id));
                if (no != null) throw new Doer.Cannot(no);
                return r;
            }
            pause(150);
        }
        throw new Doer.Cannot("I can't see an app on the phone's screen");
    }

    private String label(String id) {
        PackageManager pm = getPackageManager();
        try { return String.valueOf(pm.getApplicationLabel(pm.getApplicationInfo(id, 0))); } catch (PackageManager.NameNotFoundException e) { return id; }
    }

    private JSONObject read() throws Exception {
        AccessibilityNodeInfo r = root();
        String id = r.getPackageName().toString();
        JSONArray items = new JSONArray();
        collect(r, items, 0);
        return new JSONObject().put("title", label(id)).put("app", id).put("id", id).put("items", items);
    }

    private void collect(AccessibilityNodeInfo n, JSONArray out, int deep) throws JSONException {
        if (n == null || deep > 60 || out.length() >= MOST) return;
        if (n.isVisibleToUser()) {
            Rect b = new Rect();
            n.getBoundsInScreen(b);
            String kind = Careful.kind(String.valueOf(n.getClassName()), n.isEditable(), n.isClickable() || n.isLongClickable(), n.isCheckable(), n.isScrollable());
            boolean field = kind.equals("field"), secret = n.isPassword();
            String text = Careful.line(n.getText(), field ? 400 : 200), name = Careful.line(n.getContentDescription(), 200), value = "";
            if (field) {
                if (Build.VERSION.SDK_INT >= 26) { if (name.isEmpty()) name = Careful.line(n.getHintText(), 200); if (n.isShowingHintText()) text = ""; }
                value = secret ? "" : text;
            } else if (name.isEmpty()) name = text;
            if (name.isEmpty() && kind.equals("button") && !n.isScrollable()) name = inside(n);
            if (b.width() > 0 && b.height() > 0 && n.isEnabled() && (!name.isEmpty() || field)) {
                out.put(new JSONArray().put(kind).put(name).put(b.centerX()).put(b.centerY()).put(b.width()).put(b.height()).put(secret).put(value).put(n.isFocused())
                    .put(n.isCheckable() ? (n.isChecked() ? "on" : "off") : n.isSelected() ? "selected" : ""));
            }
        }
        for (int i = 0; i < n.getChildCount(); i++) collect(n.getChild(i), out, deep + 1);
    }

    /** The words inside a thing that has no name itself, such as a row of a list. */
    private static String inside(AccessibilityNodeInfo n) {
        StringBuilder s = new StringBuilder();
        java.util.ArrayDeque<AccessibilityNodeInfo> next = new java.util.ArrayDeque<>();
        next.add(n);
        for (int seen = 0; !next.isEmpty() && seen < 40 && s.length() < 120; seen++) {
            AccessibilityNodeInfo x = next.poll();
            String t = x == n ? "" : Careful.line(x.getText() != null ? x.getText() : x.getContentDescription(), 60);
            if (!t.isEmpty()) s.append(s.length() == 0 ? "" : " ").append(t);
            for (int i = 0; i < x.getChildCount(); i++) { AccessibilityNodeInfo c = x.getChild(i); if (c != null) next.add(c); }
        }
        return s.toString();
    }

    // -- doing --------------------------------------------------------------------------------------------------------
    /** The smallest thing at a place. */
    private static AccessibilityNodeInfo at(AccessibilityNodeInfo n, int x, int y) {
        if (n == null || !n.isVisibleToUser()) return null;
        AccessibilityNodeInfo best = null;
        Rect b = new Rect(), c = new Rect();
        n.getBoundsInScreen(b);
        if (b.contains(x, y)) best = n;
        for (int i = 0; i < n.getChildCount(); i++) {
            AccessibilityNodeInfo k = at(n.getChild(i), x, y);
            if (k == null) continue;
            k.getBoundsInScreen(c);
            if (best == null || c.width() * (long) c.height() <= b.width() * (long) b.height()) { best = k; b.set(c); }
        }
        return best;
    }

    private void tap(int x, int y, boolean hold) throws Doer.Cannot {
        AccessibilityNodeInfo n = at(root(), x, y);
        if (n != null && n.isEditable()) { n.performAction(AccessibilityNodeInfo.ACTION_FOCUS); n.performAction(AccessibilityNodeInfo.ACTION_CLICK); return; }
        for (int up = 0; n != null && up < 12; up++, n = n.getParent()) {
            if (hold ? n.isLongClickable() : n.isClickable()) { if (n.performAction(hold ? AccessibilityNodeInfo.ACTION_LONG_CLICK : AccessibilityNodeInfo.ACTION_CLICK)) return; }
        }
        throw new Doer.Cannot("That can't be tapped");
    }

    private AccessibilityNodeInfo box() throws Doer.Cannot {
        AccessibilityNodeInfo r = root(), f = r.findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
        if (f == null || !f.isEditable()) { java.util.List<AccessibilityNodeInfo> all = new java.util.ArrayList<>(); boxes(r, all, 0); f = all.size() == 1 ? all.get(0) : null; }
        if (f == null) throw new Doer.Cannot("I see no box to type into. Tell me which one to tap first");
        if (f.isPassword()) throw new Doer.Cannot("That is a password field, so you type there yourself");
        return f;
    }

    private static void boxes(AccessibilityNodeInfo n, java.util.List<AccessibilityNodeInfo> out, int deep) {
        if (n == null || deep > 60) return;
        if (n.isEditable() && n.isVisibleToUser()) out.add(n);
        for (int i = 0; i < n.getChildCount(); i++) boxes(n.getChild(i), out, deep + 1);
    }

    private void type(String text) throws Doer.Cannot {
        AccessibilityNodeInfo f = box();
        boolean hint = Build.VERSION.SDK_INT >= 26 && f.isShowingHintText();
        put(f, (hint || f.getText() == null ? "" : f.getText().toString()) + text);
    }

    private static void put(AccessibilityNodeInfo f, String all) throws Doer.Cannot {
        Bundle b = new Bundle();
        b.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, all);
        if (!f.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, b)) throw new Doer.Cannot("This app doesn't let me type there");
    }

    private void press(String keys) throws Doer.Cannot {
        switch (keys) {
            case "back": case "esc": root(); performGlobalAction(GLOBAL_ACTION_BACK); break;
            case "home": performGlobalAction(GLOBAL_ACTION_HOME); break;
            case "enter":
                if (Build.VERSION.SDK_INT < 30 || !box().performAction(ENTER)) throw new Doer.Cannot("Enter doesn't work in this app. Tell me which button to tap");
                break;
            case "backspace": {
                AccessibilityNodeInfo f = box();
                String t = f.getText() == null ? "" : f.getText().toString();
                put(f, t.isEmpty() ? "" : t.substring(0, t.offsetByCodePoints(t.length(), -1)));
                break;
            }
            default: throw new Doer.Cannot("A phone has no such key. I can press enter, back, home and backspace");
        }
    }

    private void scroll(boolean up) throws Doer.Cannot {
        AccessibilityNodeInfo big = widest(root(), null, 0);
        if (big == null || !big.performAction(up ? AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD : AccessibilityNodeInfo.ACTION_SCROLL_FORWARD)) throw new Doer.Cannot("It doesn't scroll any further");
    }

    private static AccessibilityNodeInfo widest(AccessibilityNodeInfo n, AccessibilityNodeInfo best, int deep) {
        if (n == null || deep > 60) return best;
        if (n.isScrollable() && n.isVisibleToUser()) {
            Rect a = new Rect(), b = new Rect();
            n.getBoundsInScreen(a);
            if (best != null) best.getBoundsInScreen(b);
            if (best == null || a.width() * (long) a.height() > b.width() * (long) b.height()) best = n;
        }
        for (int i = 0; i < n.getChildCount(); i++) best = widest(n.getChild(i), best, deep + 1);
        return best;
    }

    private boolean front(String id) throws Doer.Cannot {
        if (id.contentEquals(root().getPackageName())) return true;
        Intent i = getPackageManager().getLaunchIntentForPackage(id);
        if (i == null) return false;
        startActivity(i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        pause(900);
        return id.contentEquals(root().getPackageName());
    }

    // -- the bar that shows it, and stops it ------------------------------------------------------------------------------
    private void show(String tell) {
        main.removeCallbacks(hide);
        main.postDelayed(hide, 12000);
        String words = "Hestia" + (tell.isEmpty() ? " is working" : ": " + Careful.line(tell, 40)) + "\nTap here to stop";
        if (bar != null) { bar.setText(words); return; }
        TextView v = new TextView(this);
        int p = Math.round(12 * getResources().getDisplayMetrics().density);
        v.setText(words);
        v.setTextColor(Color.rgb(241, 230, 211));
        v.setBackgroundColor(Color.rgb(166, 63, 40));
        v.setTextSize(15);
        v.setGravity(Gravity.CENTER);
        v.setPadding(p, p, p, p);
        v.setOnClickListener(new View.OnClickListener() { @Override public void onClick(View x) { stopped = true; away(); } });
        WindowManager.LayoutParams l = new WindowManager.LayoutParams(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT, OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE | WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL, PixelFormat.TRANSLUCENT);
        l.gravity = Gravity.TOP;
        try { ((WindowManager) getSystemService(WINDOW_SERVICE)).addView(v, l); bar = v; } catch (RuntimeException e) { bar = null; }
    }

    private void away() {
        TextView v = bar;
        bar = null;
        if (v != null) try { ((WindowManager) getSystemService(WINDOW_SERVICE)).removeView(v); } catch (RuntimeException e) { /* already gone */ }
    }
}
