package local.hestia.voice;

import java.util.Arrays;

/**
 * Notices when somebody starts and stops talking. While asleep it hands over only the first second and a half of what was
 * said, to find out whether it began with "Hey Hestia"; the rest is thrown away unless it did. Plain Java, so it is tested on a computer.
 */
final class Ears {
    static final int RATE = 16000, FRAME = 320;                     // 20 ms
    private static final int START = 5, CHECK = 85, PRE = 20, PAUSE = 22, LONGEST = 1000;   // in frames

    interface Out {
        /** The start of something said while asleep. Answer with {@link #verdict}. */
        void check(short[] start, int id);

        /** A whole sentence that is meant for Hestia. */
        void said(short[] all, boolean awake);
    }

    private final Out out;
    private short[] buf = new short[RATE * 25];
    private int n, loud, quiet, voiced, id;
    private double floor = 0.004;
    private boolean talking, asked, skip, awake;
    private Boolean verdict;
    private short[] held;

    Ears(Out out) { this.out = out; }

    /** Whether the next sentence needs no wake phrase. */
    synchronized void awake(boolean on) { if (!talking) awake = on; }

    /** Forget everything heard so far, such as Hestia's own voice. */
    synchronized void reset() { n = loud = quiet = voiced = 0; talking = asked = skip = false; verdict = null; held = null; id++; }

    synchronized boolean busy() { return talking || held != null; }

    /** The answer to {@link Out#check}. */
    synchronized void verdict(int which, boolean yes) {
        if (which != id) return;
        verdict = yes;
        if (held != null) {
            short[] all = held;
            held = null;
            n = 0;
            if (yes) out.said(all, false);
        } else if (!yes && talking) {
            talking = false;
            skip = true;
            n = quiet = 0;
        }
    }

    /** One frame of sound. */
    synchronized void feed(short[] f) {
        double sum = 0;
        for (short s : f) sum += (double) s * s;
        double r = Math.sqrt(sum / f.length) / 32768;
        boolean voice = r > Math.max(0.006, floor * 3);
        if (!talking) floor = r < floor ? floor * 0.9 + r * 0.1 : floor * 0.998 + r * 0.002;
        if (skip) {                                                  // somebody else is talking: wait for a pause
            quiet = voice ? 0 : quiet + 1;
            if (quiet >= PAUSE) { skip = false; quiet = 0; }
            return;
        }
        if (held != null) return;
        add(f);
        if (!talking) {
            loud = voice ? loud + 1 : 0;
            if (n > PRE * FRAME) { System.arraycopy(buf, n - PRE * FRAME, buf, 0, PRE * FRAME); n = PRE * FRAME; }
            if (loud >= START) { talking = true; asked = false; verdict = null; quiet = 0; voiced = loud; loud = 0; id++; }
            return;
        }
        quiet = voice ? 0 : quiet + 1;
        if (voice) voiced++;
        if (!awake && !asked && n >= CHECK * FRAME) ask();
        if (quiet >= (awake ? 45 : 40) || n >= LONGEST * FRAME) end();
    }

    private void add(short[] f) {
        if (n + f.length > buf.length) return;
        System.arraycopy(f, 0, buf, n, f.length);
        n += f.length;
    }

    private void ask() { asked = true; out.check(Arrays.copyOf(buf, Math.min(n, CHECK * FRAME)), id); }

    private void end() {
        short[] all = Arrays.copyOf(buf, n);
        talking = false;
        n = quiet = 0;
        if (voiced < 12) return;                                     // a click or a cough
        if (awake) { out.said(all, true); return; }
        if (!asked) { held = all; asked = true; out.check(Arrays.copyOf(all, Math.min(all.length, CHECK * FRAME)), id); return; }
        if (verdict == null) held = all;                             // the answer is still on its way
        else if (verdict) out.said(all, false);
    }

    /** Sound as a WAV file. */
    static byte[] wav(short[] s) {
        java.nio.ByteBuffer b = java.nio.ByteBuffer.allocate(44 + s.length * 2).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        b.put(new byte[] {'R', 'I', 'F', 'F'}).putInt(36 + s.length * 2).put(new byte[] {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '}).putInt(16).putShort((short) 1).putShort((short) 1)
            .putInt(RATE).putInt(RATE * 2).putShort((short) 2).putShort((short) 16).put(new byte[] {'d', 'a', 't', 'a'}).putInt(s.length * 2);
        for (short x : s) b.putShort(x);
        return b.array();
    }
}
