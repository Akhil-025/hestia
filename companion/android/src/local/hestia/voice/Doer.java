package local.hestia.voice;

import android.Manifest;
import android.app.SearchManager;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.pm.ResolveInfo;
import android.database.Cursor;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.media.AudioManager;
import android.net.Uri;
import android.provider.AlarmClock;
import android.provider.ContactsContract.CommonDataKinds.Phone;
import android.provider.MediaStore;
import android.telephony.SmsManager;

import org.json.JSONObject;

import java.util.Locale;

/** Does on this phone what Hestia worked out: calls, texts, apps, alarms. */
final class Doer {
    /** Something that can't be done, in a sentence for you. */
    static final class Cannot extends Exception {
        Cannot(String why) { super(why); }
    }

    private final Context c;

    Doer(Context c) { this.c = c; }

    void run(JSONObject a) throws Cannot {
        String what = a.optString("do");
        try {
            switch (what) {
                case "call":
                    need(Manifest.permission.CALL_PHONE, "make calls");
                    start(new Intent(Intent.ACTION_CALL, Uri.fromParts("tel", number(a), null)));
                    break;
                case "text":
                    if (c.checkSelfPermission(Manifest.permission.SEND_SMS) != PackageManager.PERMISSION_GRANTED) {        // Android withholds it from apps outside the Play Store: open the message instead
                        start(new Intent(Intent.ACTION_SENDTO, Uri.fromParts("smsto", number(a), null)).putExtra("sms_body", a.getString("text")));
                        throw new Cannot("I put the text in your messages app. Tap send there. To let me send texts myself, open the Hestia app and follow the note about restricted settings.");
                    }
                    SmsManager sms = SmsManager.getDefault();
                    sms.sendMultipartTextMessage(number(a), null, sms.divideMessage(a.getString("text")), null, null);
                    break;
                case "whatsapp":
                    String n = number(a).replaceAll("\\D", "");
                    web("https://wa.me/" + (n.length() == 10 ? "91" + n : n) + "?text=" + Uri.encode(a.getString("text")));
                    break;
                case "navigate":
                    Intent go = new Intent(Intent.ACTION_VIEW, Uri.parse("google.navigation:q=" + Uri.encode(a.getString("to"))));
                    if (go.resolveActivity(c.getPackageManager()) != null) start(go); else web(a.getString("url"));
                    break;
                case "open":
                    open(a.getString("app"), a.optString("url"));
                    break;
                case "play":
                    play(a.getString("what"), a.optString("on"), a.optString("url"));
                    break;
                case "alarm":
                    start(new Intent(AlarmClock.ACTION_SET_ALARM).putExtra(AlarmClock.EXTRA_HOUR, a.getInt("hour")).putExtra(AlarmClock.EXTRA_MINUTES, a.getInt("minute"))
                        .putExtra(AlarmClock.EXTRA_MESSAGE, a.optString("label", "")).putExtra(AlarmClock.EXTRA_SKIP_UI, true));
                    break;
                case "timer":
                    start(new Intent(AlarmClock.ACTION_SET_TIMER).putExtra(AlarmClock.EXTRA_LENGTH, a.getInt("seconds")).putExtra(AlarmClock.EXTRA_SKIP_UI, true));
                    break;
                case "torch":
                    torch(a.getBoolean("on"));
                    break;
                case "camera":
                    start(new Intent(MediaStore.INTENT_ACTION_STILL_IMAGE_CAMERA).putExtra("android.intent.extras.CAMERA_FACING", a.optBoolean("front") ? 1 : 0));
                    break;
                case "volume":
                    AudioManager am = (AudioManager) c.getSystemService(Context.AUDIO_SERVICE);
                    int most = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC);
                    int to = a.has("level") ? Math.round(most * a.getInt("level") / 100f) : am.getStreamVolume(AudioManager.STREAM_MUSIC) + a.optInt("step") * Math.max(1, most / 7);
                    am.setStreamVolume(AudioManager.STREAM_MUSIC, Math.max(0, Math.min(most, to)), AudioManager.FLAG_SHOW_UI);
                    break;
                default:
                    throw new Cannot("This phone can't do that yet.");
            }
        } catch (Cannot e) {
            throw e;
        } catch (android.content.ActivityNotFoundException e) {
            throw new Cannot("No app on this phone can do that.");
        } catch (Exception e) {
            throw new Cannot("The phone didn't allow that.");
        }
    }

    private void start(Intent i) { c.startActivity(i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)); }

    void web(String url) throws Cannot {
        Uri u = Uri.parse(url);
        if (!"https".equals(u.getScheme()) && !"http".equals(u.getScheme())) throw new Cannot("I only open web addresses.");
        start(new Intent(Intent.ACTION_VIEW, u));
    }

    private void need(String permission, String what) throws Cannot {
        if (c.checkSelfPermission(permission) != PackageManager.PERMISSION_GRANTED) throw new Cannot("I'm not allowed to " + what + ". Open the Hestia app and turn it on.");
    }

    /** The number Hestia sent, or the one in this phone's contacts. */
    private String number(JSONObject a) throws Cannot {
        String given = a.optString("number"), who = a.optString("who").replaceFirst("(?i)^(?:my|the) ", "");
        if (!given.isEmpty()) return given;
        if (who.matches("[+\\d ()-]{3,20}")) return who.replaceAll("[^+\\d]", "");
        need(Manifest.permission.READ_CONTACTS, "read your contacts");
        String best = null, w = who.toLowerCase(Locale.ROOT);
        int score = 0;
        try (Cursor q = c.getContentResolver().query(Uri.withAppendedPath(Phone.CONTENT_FILTER_URI, Uri.encode(who)), new String[] {Phone.DISPLAY_NAME, Phone.NUMBER, Phone.TYPE, Phone.STARRED}, null, null, null)) {
            while (q != null && q.moveToNext()) {
                String name = String.valueOf(q.getString(0)).toLowerCase(Locale.ROOT);
                int s = (name.equals(w) ? 100 : name.startsWith(w + " ") ? 50 : (" " + name + " ").contains(" " + w + " ") ? 30 : 5) + (q.getInt(3) > 0 ? 10 : 0) + (q.getInt(2) == Phone.TYPE_MOBILE ? 3 : 0);
                if (s > score) { score = s; best = q.getString(1); }
            }
        }
        if (best == null) throw new Cannot("I found nobody called " + who + " in your contacts.");
        return best;
    }

    private void open(String app, String url) throws Cannot {
        PackageManager pm = c.getPackageManager();
        String w = app.toLowerCase(Locale.ROOT).trim(), hit = null;
        int score = 0;
        for (ResolveInfo r : pm.queryIntentActivities(new Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER), 0)) {
            String name = r.loadLabel(pm).toString().toLowerCase(Locale.ROOT);
            int s = name.equals(w) ? 100 : name.replace(" ", "").equals(w.replace(" ", "")) ? 90 : name.startsWith(w) ? 60 - name.length() : name.contains(w) ? 40 - name.length() : 0;
            if (s > score) { score = s; hit = r.activityInfo.packageName; }
        }
        if (hit != null) start(pm.getLaunchIntentForPackage(hit));
        else if (!url.isEmpty()) web(url);
        else throw new Cannot("I found no app called " + app + " on this phone.");
    }

    private void play(String what, String on, String url) throws Cannot {
        String app = on.equals("spotify") ? "com.spotify.music" : on.equals("youtube music") ? "com.google.android.apps.youtube.music" : null;
        Intent i = new Intent(MediaStore.INTENT_ACTION_MEDIA_PLAY_FROM_SEARCH).putExtra(MediaStore.EXTRA_MEDIA_FOCUS, "vnd.android.cursor.item/*").putExtra(SearchManager.QUERY, what);
        if (app != null) i.setPackage(app);
        if (!on.equals("youtube") && i.resolveActivity(c.getPackageManager()) != null) start(i); else web(url);
    }

    private void torch(boolean on) throws Exception {
        CameraManager m = (CameraManager) c.getSystemService(Context.CAMERA_SERVICE);
        for (String id : m.getCameraIdList()) {
            if (Boolean.TRUE.equals(m.getCameraCharacteristics(id).get(CameraCharacteristics.FLASH_INFO_AVAILABLE))) { m.setTorchMode(id, on); return; }
        }
        throw new Cannot("This phone has no torch.");
    }
}
