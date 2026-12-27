package local.hestia.voice;

/** Runs the Android app's listening and its connection to Hestia on a computer; started by tests/test_voice_phone.py. */
public final class EarsTest {
    static short[] sound(double level, int ms, int seed) {
        java.util.Random r = new java.util.Random(seed);
        short[] a = new short[Ears.RATE * ms / 1000];
        for (int i = 0; i < a.length; i++) a[i] = (short) (r.nextGaussian() * level * 32767);
        return a;
    }

    static final java.util.List<String> log = new java.util.ArrayList<>();
    static Ears ears;
    static Hub hub;

    static void play(double level, int ms) {
        short[] a = sound(level, ms, 7);
        for (int i = 0; i + Ears.FRAME <= a.length; i += Ears.FRAME) ears.feed(java.util.Arrays.copyOfRange(a, i, i + Ears.FRAME));
    }

    public static void main(String[] args) throws Exception {
        hub = new Hub(args[0], "");
        String key = hub.json("/api/devices/join", "{\"code\":\"" + args[1] + "\",\"name\":\"Pixel\",\"kind\":\"phone\"}", 10).replaceAll("(?s).*\"key\"\\s*:\\s*\"([^\"]+)\".*", "$1");
        hub = new Hub(args[0], key);
        hub.json("/api/device/report", "{\"companion\":true,\"voice\":\"android\",\"actions\":[\"say\"],\"battery\":70}", 10);
        ears = new Ears(new Ears.Out() {
            @Override public void check(short[] s, int id) {
                try {
                    boolean yes = hub.call("/api/device/voice?step=check", "audio/wav", Ears.wav(s), 10).replace(" ", "").contains("\"woke\":true");
                    log.add("check " + s.length * 1000 / Ears.RATE + " " + yes);
                    ears.verdict(id, yes);
                } catch (Exception e) { log.add("failed " + e.getMessage()); }
            }
            @Override public void said(short[] a, boolean awake) {
                try { log.add("said " + awake + " " + hub.call("/api/device/voice?step=" + (awake ? "talk" : "wake"), "audio/wav", Ears.wav(a), 10).replaceAll("\\s+", " ")); } catch (Exception e) { log.add("failed " + e.getMessage()); }
            }
        });
        play(0.001, 1000);
        play(0.05, 100); play(0.001, 1000); log.add("-- click");
        play(0.05, 4000); play(0.001, 1000); log.add("-- television");
        play(0.2, 3000); play(0.001, 1000); log.add("-- long request");
        play(0.2, 900); play(0.001, 1000); log.add("-- short request");
        ears.awake(true); play(0.1, 1200); play(0.001, 1200); log.add("-- while awake");
        try { new Hub(args[0], "wrong").call("/api/device/errands?wait=0", null, null, 5); } catch (Hub.Refused e) { log.add("refused " + e.code); }
        for (String l : log) System.out.println(l);
    }
}
