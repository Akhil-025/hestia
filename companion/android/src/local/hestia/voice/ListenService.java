package local.hestia.voice;

import android.app.Notification;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.SharedPreferences;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.media.RingtoneManager;
import android.media.Ringtone;
import android.media.ToneGenerator;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import android.os.SystemClock;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.IOException;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Listens for "Hey Hestia" while the phone is in your pocket, passes on what you say, speaks the answer and does what it asks for. */
public final class ListenService extends Service implements Ears.Out {
    static final String TALK = "talk", STOP = "stop", TELL = "tell";
    static volatile String state = "Off";
    static volatile boolean running;

    private final Handler main = new Handler(Looper.getMainLooper());
    private final ExecutorService net = Executors.newSingleThreadExecutor();
    private final Ears ears = new Ears(this);
    private volatile boolean alive, speaking, thinking;
    private volatile long awakeUntil;
    private long lostSaid;
    private Hub hub;
    private Doer doer;
    private TextToSpeech tts;
    private PowerManager.WakeLock lock;
    private ToneGenerator tone;
    private Runnable after;

    @Override public IBinder onBind(Intent i) { return null; }

    @Override public int onStartCommand(Intent i, int flags, int id) {
        if (i != null && STOP.equals(i.getAction())) {
            prefs(this).edit().putBoolean("on", false).apply();
            stopSelf();
            return START_NOT_STICKY;
        }
        startForeground(1, note("Say \"Hey Hestia\""));
        if (!alive) begin();
        if (i != null && TALK.equals(i.getAction())) { beep(); wakeFor(9000); }
        if (i != null && TELL.equals(i.getAction())) send(new Job() { @Override public void run() throws Exception { report(); } }, new Runnable() { @Override public void run() { } }, false);
        return START_STICKY;
    }

    static SharedPreferences prefs(Context c) { return c.getSharedPreferences("hestia", MODE_PRIVATE); }

    /** Start the service in the way this version of Android wants. */
    static void start(Context c, String action) {
        Intent i = new Intent(c, ListenService.class).setAction(action);
        if (Build.VERSION.SDK_INT >= 26) {
            try { Context.class.getMethod("startForegroundService", Intent.class).invoke(c, i); return; } catch (ReflectiveOperationException e) { return; }
        }
        c.startService(i);
    }

    private void begin() {
        SharedPreferences p = prefs(this);
        hub = new Hub(p.getString("hub", ""), p.getString("key", ""));
        doer = new Doer(this);
        if (hub.key.isEmpty()) { stopSelf(); return; }
        alive = running = true;
        lock = ((PowerManager) getSystemService(POWER_SERVICE)).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "hestia:listen");
        lock.acquire();
        try { tone = new ToneGenerator(AudioManager.STREAM_MUSIC, 70); } catch (RuntimeException e) { tone = null; }
        tts = new TextToSpeech(this, new TextToSpeech.OnInitListener() { @Override public void onInit(int s) { if (s == TextToSpeech.SUCCESS && tts != null) { Locale l = Locale.getDefault(); if (tts.isLanguageAvailable(l) >= 0) tts.setLanguage(l); } } });
        tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
            @Override public void onStart(String id) { }
            @Override public void onDone(String id) { main.post(new Runnable() { @Override public void run() { spoken(); } }); }
            @Override public void onError(String id) { main.post(new Runnable() { @Override public void run() { spoken(); } }); }
        });
        new Thread(new Runnable() { @Override public void run() { listen(); } }, "hestia-ears").start();
        new Thread(new Runnable() { @Override public void run() { errands(); } }, "hestia-errands").start();
    }

    @Override public void onDestroy() {
        alive = running = false;
        if (tts != null) { tts.shutdown(); tts = null; }
        if (tone != null) tone.release();
        if (lock != null && lock.isHeld()) lock.release();
        net.shutdownNow();
        state = "Off";
        super.onDestroy();
    }

    // -- hearing ----------------------------------------------------------------------------------------------------
    private void listen() {
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_AUDIO);
        AudioManager am = (AudioManager) getSystemService(AUDIO_SERVICE);
        short[] f = new short[Ears.FRAME];
        while (alive) {
            AudioRecord rec = null;
            try {
                int size = Math.max(AudioRecord.getMinBufferSize(Ears.RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT), Ears.RATE);
                rec = new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, Ears.RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, size);
                rec.startRecording();
                if (rec.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) throw new IllegalStateException();
                show("Say \"Hey Hestia\"");
                while (alive) {
                    int got = 0;
                    while (got < f.length) {
                        int k = rec.read(f, got, f.length - got);
                        if (k <= 0) throw new IllegalStateException();
                        got += k;
                    }
                    if (am.getMode() != AudioManager.MODE_NORMAL) {      // you are on a call: give the microphone back
                        ears.reset();
                        break;
                    }
                    if (speaking || thinking) { ears.reset(); continue; }
                    ears.awake(SystemClock.elapsedRealtime() < awakeUntil);
                    ears.feed(f);
                }
            } catch (RuntimeException e) {
                show("The microphone is in use or not allowed");
            } finally {
                if (rec != null) rec.release();
            }
            pause(3000);
        }
    }

    @Override public void check(short[] start, int id) {
        send(new Job() { @Override public void run() throws Exception {
            boolean yes = new JSONObject(hub.call("/api/device/voice?step=check", "audio/wav", Ears.wav(start), 15)).optBoolean("woke");
            if (yes) beep();
            ears.verdict(id, yes);
        } }, new Runnable() { @Override public void run() { ears.verdict(id, false); } }, false);
    }

    @Override public void said(short[] all, boolean awake) {
        thinking = true;
        show("Thinking");
        send(new Job() { @Override public void run() throws Exception { answer(new JSONObject(hub.call("/api/device/voice?step=" + (awake ? "talk" : "wake"), "audio/wav", Ears.wav(all), 120))); } }, new Runnable() { @Override public void run() { thinking = false; } }, true);
    }

    private void answer(JSONObject a) {
        JSONArray todo = a.optJSONArray("do");
        String words = a.optString("say");
        boolean woke = a.optBoolean("woke"), listen = a.optInt("listen") == 1, nothing = !woke || words.isEmpty() && (todo == null || todo.length() == 0);
        main.post(new Runnable() { @Override public void run() {
            thinking = false;
            if (nothing) { awakeUntil = 0; show("Say \"Hey Hestia\""); return; }
            boolean leaves = false;
            for (int i = 0; todo != null && i < todo.length(); i++) leaves |= !"torch volume timer alarm text".contains(todo.optJSONObject(i).optString("do"));
            boolean stay = !leaves;
            speak(words, new Runnable() { @Override public void run() {
                for (int i = 0; todo != null && i < todo.length(); i++) {
                    try { doer.run(todo.optJSONObject(i)); } catch (Doer.Cannot e) { speak(e.getMessage(), new Runnable() { @Override public void run() { wakeFor(6000); } }); return; }
                }
                if (listen || stay) wakeFor(listen ? 9000 : 6000); else show("Say \"Hey Hestia\"");
            } });
        } });
    }

    // -- talking to the hub ---------------------------------------------------------------------------------------------
    private interface Job { void run() throws Exception; }

    private void send(Job job, Runnable failed, boolean tell) {
        try {
            net.execute(new Runnable() { @Override public void run() {
                try {
                    job.run();
                    if (state.startsWith("Can't") || state.startsWith("Hestia no")) show("Say \"Hey Hestia\"");
                } catch (Exception e) {
                    failed.run();
                    String why = e instanceof Hub.Refused ? (((Hub.Refused) e).code == 401 ? "Hestia no longer knows this phone. Connect it again" : e.getMessage()) : "Can't reach Hestia";
                    show(why);
                    if (tell && SystemClock.elapsedRealtime() - lostSaid > 5000) { lostSaid = SystemClock.elapsedRealtime(); main.post(new Runnable() { @Override public void run() { speak(why, null); } }); }
                }
            } });
        } catch (java.util.concurrent.RejectedExecutionException e) { failed.run(); }
    }

    /** Ask the hub for errands: a reminder to say, a link to open, a phone to find. */
    private void errands() {
        long told = 0;
        int bad = 0;
        while (alive) {
            try {
                if (told == 0 || SystemClock.elapsedRealtime() - told > 600000) { report(); told = SystemClock.elapsedRealtime(); }
                JSONArray list = new JSONArray(hub.call("/api/device/errands?wait=25", null, null, 45));
                bad = 0;
                for (int i = 0; i < list.length(); i++) errand(list.getJSONObject(i));
            } catch (Exception e) {
                bad++;
                pause(Math.min(120000, 5000L * bad));
            }
        }
    }

    private void report() throws Exception { Phone.send(this); }

    private void errand(JSONObject e) throws Exception {
        String what = e.getString("action");
        JSONObject a = e.optJSONObject("args") == null ? new JSONObject() : e.getJSONObject("args"), result = new JSONObject();
        boolean ok = true;
        try {
            switch (what) {
                case "notify": message(a.optString("title", "Hestia"), a.optString("text")); if (prefs(this).getBoolean("aloud", true)) aloud(a.optString("text"), 20); break;
                case "say": aloud(a.optString("text"), 60); break;
                case "ring": ring(); result.put("text", "Ringing"); break;
                case "open": doer.web(a.optString("url")); break;
                case "volume": doer.run(new JSONObject().put("do", "volume").put("level", (int) Double.parseDouble(a.optString("level", "50")))); break;
                case "hands": result = HandsService.act(a); break;
                case "sync": Phone.send(this); result.put("text", "Sent"); break;
                case "security":
                    if (!prefs(this).getBoolean("safety", false)) { ok = false; result.put("text", "Checking its security isn't allowed on this phone. Switch it on in Hestia's app"); }
                    else if ("look".equals(a.optString("do"))) result = new Safety(this).look();
                    else if ("open".equals(a.optString("do"))) startActivity(Safety.page(a.optString("id")));
                    else { ok = false; result.put("text", "No app may change these settings on a phone"); }
                    break;
                default: ok = false; result.put("text", "A phone can't do that");
            }
        } catch (Exception x) { ok = false; result.put("text", String.valueOf(x.getMessage())); }
        hub.json("/api/device/errands/" + e.getInt("id"), new JSONObject().put("ok", ok).put("result", result).toString(), 20);
    }

    /** Say something as soon as no answer is being given, so that it never cuts one off. */
    private void aloud(final String text, final int tries) {
        main.postDelayed(new Runnable() { @Override public void run() {
            if (!alive) return;
            if (!speaking && !thinking && !ears.busy()) speak(text, null); else if (tries > 0) aloud(text, tries - 1);
        } }, tries == 20 || tries == 60 ? 0 : 1500);
    }

    private void ring() {
        AudioManager am = (AudioManager) getSystemService(AUDIO_SERVICE);
        am.setStreamVolume(AudioManager.STREAM_ALARM, am.getStreamMaxVolume(AudioManager.STREAM_ALARM), 0);
        Ringtone r = RingtoneManager.getRingtone(this, RingtoneManager.getDefaultUri(RingtoneManager.TYPE_ALARM));
        if (r == null) return;
        r.setStreamType(AudioManager.STREAM_ALARM);
        r.play();
        main.postDelayed(new Runnable() { @Override public void run() { r.stop(); } }, 12000);
    }

    // -- speaking ---------------------------------------------------------------------------------------------------------
    private void speak(String text, Runnable then) {
        if (tts == null) return;
        after = then;
        if (text == null || text.isEmpty()) { spoken(); return; }
        speaking = true;
        show("Speaking");
        String t = text.length() > 3900 ? text.substring(0, 3900) : text;
        if (tts.speak(t, TextToSpeech.QUEUE_FLUSH, new Bundle(), "h" + SystemClock.uptimeMillis()) != TextToSpeech.SUCCESS) { spoken(); return; }
        main.removeCallbacks(late);
        main.postDelayed(late, 8000 + t.length() * 120L);               // some voices never say that they are done
    }

    private final Runnable late = new Runnable() { @Override public void run() { spoken(); } };

    private void spoken() {
        main.removeCallbacks(late);
        speaking = false;
        Runnable r = after;
        after = null;
        if (r != null) r.run(); else show("Say \"Hey Hestia\"");
    }

    private void wakeFor(long ms) {
        awakeUntil = SystemClock.elapsedRealtime() + ms;
        show("Listening");
        main.postDelayed(new Runnable() { @Override public void run() { if (alive && !ears.busy() && !thinking && !speaking && SystemClock.elapsedRealtime() >= awakeUntil) show("Say \"Hey Hestia\""); } }, ms + 100);
    }

    private void beep() { if (tone != null) tone.startTone(ToneGenerator.TONE_PROP_BEEP, 120); }

    private static void pause(long ms) { try { Thread.sleep(ms); } catch (InterruptedException e) { Thread.currentThread().interrupt(); } }

    // -- the notification -----------------------------------------------------------------------------------------------------
    private void show(String s) {
        if (!alive || s.equals(state)) return;
        state = s;
        ((NotificationManager) getSystemService(NOTIFICATION_SERVICE)).notify(1, note(s));
    }

    private void message(String title, String text) {
        Notification.Builder b = builder(this, "news", "Messages", 4).setSmallIcon(R.drawable.ic_flame).setContentTitle(title).setContentText(text).setStyle(new Notification.BigTextStyle().bigText(text)).setAutoCancel(true)
            .setContentIntent(PendingIntent.getActivity(this, 3, new Intent(this, MainActivity.class), immutable()));
        ((NotificationManager) getSystemService(NOTIFICATION_SERVICE)).notify((int) (SystemClock.uptimeMillis() % 100000) + 10, b.build());
    }

    private Notification note(String s) {
        return builder(this, "listen", "Listening", 2).setSmallIcon(R.drawable.ic_flame).setContentTitle("Hestia").setContentText(s).setOngoing(true)
            .setContentIntent(PendingIntent.getActivity(this, 1, new Intent(this, MainActivity.class), immutable()))
            .addAction(new Notification.Action.Builder(null, "Talk", PendingIntent.getService(this, 2, new Intent(this, ListenService.class).setAction(TALK), immutable())).build())
            .addAction(new Notification.Action.Builder(null, "Stop listening", PendingIntent.getService(this, 4, new Intent(this, ListenService.class).setAction(STOP), immutable())).build()).build();
    }

    static int immutable() { return PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE; }

    /** Channels came with Android 8; this app is built against 6, so they are reached by name. */
    static Notification.Builder builder(Context c, String channel, String name, int importance) {
        Notification.Builder b = new Notification.Builder(c);
        if (Build.VERSION.SDK_INT >= 26) {
            try {
                Class<?> k = Class.forName("android.app.NotificationChannel");
                Object ch = k.getConstructor(String.class, CharSequence.class, int.class).newInstance(channel, name, importance);
                NotificationManager.class.getMethod("createNotificationChannel", k).invoke(c.getSystemService(NOTIFICATION_SERVICE), ch);
                Notification.Builder.class.getMethod("setChannelId", String.class).invoke(b, channel);
            } catch (ReflectiveOperationException e) { /* without a channel Android shows nothing, but the service still runs */ }
        }
        return b;
    }
}
