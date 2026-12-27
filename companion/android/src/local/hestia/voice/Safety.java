package local.hestia.voice;

import android.app.KeyguardManager;
import android.app.admin.DevicePolicyManager;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageManager;
import android.os.Build;
import android.provider.Settings;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.text.SimpleDateFormat;
import java.util.List;
import java.util.Locale;

/** Looks how well this phone is protected. It only reads; Android lets no app change these settings, so it opens the right page. */
final class Safety {
    private static final String STORES = "com.android.vending com.oneplus.market com.oppo.market com.heytap.market com.sec.android.app.samsungapps com.amazon.venezia com.xiaomi.mipicks org.fdroid.fdroid";
    private final Context c;

    Safety(Context c) { this.c = c; }

    JSONObject look() throws JSONException {
        JSONArray a = new JSONArray();
        a.put(row("lock", ((KeyguardManager) c.getSystemService(Context.KEYGUARD_SERVICE)).isDeviceSecure(), ""));
        a.put(patch());
        a.put(row("adb", global("adb_enabled", 0) == 0 && global("adb_wifi_enabled", 0) == 0, ""));
        a.put(row("play", global("package_verifier_user_consent", 1) > 0, ""));
        String dns = Settings.Global.getString(c.getContentResolver(), "private_dns_mode");
        a.put(row("dns", !"hostname".equals(dns), "hostname".equals(dns) ? String.valueOf(Settings.Global.getString(c.getContentResolver(), "private_dns_specifier")) : ""));
        String access = readers(), admins = admins(), loose = loose();
        a.put(row("access", access.isEmpty(), access));
        a.put(row("admins", admins.isEmpty(), admins));
        a.put(row("sources", loose.isEmpty(), loose));
        return new JSONObject().put("system", "android").put("checks", a);
    }

    private static JSONObject row(String id, boolean ok, String value) throws JSONException { return new JSONObject().put("id", id).put("state", ok ? "ok" : "open").put("value", value.length() > 280 ? value.substring(0, 280) : value); }

    private JSONObject patch() throws JSONException {
        String day = Build.VERSION.SECURITY_PATCH;
        try {
            long old = (System.currentTimeMillis() - new SimpleDateFormat("yyyy-MM-dd", Locale.ROOT).parse(day).getTime()) / 86400000L;
            return row("patch", old <= 92, old <= 92 ? "" : "from " + day);
        } catch (java.text.ParseException e) { return new JSONObject().put("id", "patch").put("state", "unknown").put("value", day); }
    }

    private int global(String name, int otherwise) { return Settings.Global.getInt(c.getContentResolver(), name, otherwise); }

    /** Apps that may read and press everything on the screen. Those that came with the phone don't count. */
    private String readers() {
        String s = Settings.Secure.getString(c.getContentResolver(), Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES);
        StringBuilder out = new StringBuilder();
        if (s != null) for (String one : s.split(":")) { ComponentName n = ComponentName.unflattenFromString(one); if (n != null && !own(n.getPackageName())) add(out, n.getPackageName()); }
        return out.toString();
    }

    private String admins() {
        List<ComponentName> l = ((DevicePolicyManager) c.getSystemService(Context.DEVICE_POLICY_SERVICE)).getActiveAdmins();
        StringBuilder out = new StringBuilder();
        if (l != null) for (ComponentName n : l) if (!own(n.getPackageName())) add(out, n.getPackageName());
        return out.toString();
    }

    /** Apps that didn't come from a store. */
    private String loose() {
        PackageManager p = c.getPackageManager();
        StringBuilder out = new StringBuilder();
        for (ApplicationInfo i : p.getInstalledApplications(0)) {
            if ((i.flags & (ApplicationInfo.FLAG_SYSTEM | ApplicationInfo.FLAG_UPDATED_SYSTEM_APP)) != 0 || i.packageName.equals(c.getPackageName())) continue;
            String from;
            try { from = p.getInstallerPackageName(i.packageName); } catch (IllegalArgumentException e) { continue; }
            if (from == null || !(" " + STORES + " ").contains(" " + from + " ")) add(out, i.packageName);
        }
        return out.toString();
    }

    private boolean own(String name) {
        try { return (c.getPackageManager().getApplicationInfo(name, 0).flags & ApplicationInfo.FLAG_SYSTEM) != 0; } catch (PackageManager.NameNotFoundException e) { return false; }
    }

    private void add(StringBuilder out, String name) {
        String label = name;
        try { label = String.valueOf(c.getPackageManager().getApplicationLabel(c.getPackageManager().getApplicationInfo(name, 0))); } catch (PackageManager.NameNotFoundException e) { /* its technical name will do */ }
        if (out.length() > 0) out.append(", ");
        out.append(label);
    }

    /** The page of Android's settings for a point. */
    static Intent page(String id) {
        String a;
        switch (id) {
            case "lock": a = "android.app.action.SET_NEW_PASSWORD"; break;
            case "patch": a = "android.settings.SYSTEM_UPDATE_SETTINGS"; break;
            case "adb": a = Settings.ACTION_APPLICATION_DEVELOPMENT_SETTINGS; break;
            case "access": a = Settings.ACTION_ACCESSIBILITY_SETTINGS; break;
            case "sources": a = "android.settings.MANAGE_UNKNOWN_APP_SOURCES"; break;
            case "dns": a = Settings.ACTION_WIRELESS_SETTINGS; break;
            case "rights": a = Settings.ACTION_PRIVACY_SETTINGS; break;
            default: a = Settings.ACTION_SECURITY_SETTINGS;
        }
        return new Intent(a).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
    }
}
