package local.hestia.voice;

import java.util.Calendar;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TimeZone;

/** The arithmetic behind a day: steps and screen time. No Android in here, so that it can be tested on any computer. */
final class Tally {
    static final int RESUMED = 1, PAUSED = 2, SCREEN_OFF = 16, UNLOCKED = 18, STOPPED = 23, SHUTDOWN = 26, STARTUP = 27;

    private Tally() { }

    /** Something that happened on the screen. */
    static final class Event {
        final int type;
        final long at;
        final String app, page;

        Event(int type, long at, String app, String page) { this.type = type; this.at = at; this.app = app == null ? "" : app; this.page = page == null ? "" : page; }
    }

    /** A day on the screen: milliseconds, unlocks, and for each app milliseconds and how often it was opened. */
    static final class Screen {
        long on;
        int unlocks;
        final Map<String, long[]> apps = new HashMap<>();
    }

    static long midnight(long at, TimeZone zone, int days) {
        Calendar c = Calendar.getInstance(zone);
        c.setTimeInMillis(at);
        c.set(Calendar.HOUR_OF_DAY, 0);
        c.set(Calendar.MINUTE, 0);
        c.set(Calendar.SECOND, 0);
        c.set(Calendar.MILLISECOND, 0);
        c.add(Calendar.DAY_OF_MONTH, days);
        return c.getTimeInMillis();
    }

    static String day(long at, TimeZone zone) {
        Calendar c = Calendar.getInstance(zone);
        c.setTimeInMillis(at);
        return String.format(java.util.Locale.ROOT, "%04d-%02d-%02d", c.get(Calendar.YEAR), c.get(Calendar.MONTH) + 1, c.get(Calendar.DAY_OF_MONTH));
    }

    /**
     * Add the steps since the last look. The phone only knows its steps since it was switched on, so a restart starts again from
     * zero, and steps over midnight are shared out by time.
     */
    static void steps(Map<String, Double> days, long lastCount, long lastAt, long count, long at, long boot, TimeZone zone) {
        long from, more;
        if (lastAt <= 0) {                                   // the first look: only what surely belongs to today
            if (boot < midnight(at, zone, 0)) return;
            from = boot;
            more = count;
        } else if (count < lastCount || boot > lastAt + 60000) {
            from = Math.max(boot, lastAt);
            more = count;
        } else {
            from = lastAt;
            more = count - lastCount;
        }
        if (more <= 0) return;
        from = Math.min(from, at);
        double all = Math.max(1, at - from);
        for (long a = from; ; ) {
            long next = midnight(a, zone, 1), b = Math.min(next, at);
            double part = at == from ? more : more * (b - a) / all;
            Double had = days.get(day(a, zone));
            days.put(day(a, zone), (had == null ? 0 : had) + part);
            if (b >= at) return;
            a = b;
        }
    }

    /** Screen time between two moments. Events must be in order and may start earlier, to know what was open then. */
    static Screen screen(List<Event> events, long from, long to, Set<String> leaveOut) {
        Screen s = new Screen();
        Map<String, Set<String>> open = new HashMap<>();
        Map<String, Long> since = new HashMap<>();
        long lit = -1;
        String last = "";
        for (Event e : events) {
            if (e.at >= to) break;
            long at = Math.max(e.at, from);
            if (e.type == RESUMED) {
                Set<String> pages = open.get(e.app);
                if (pages == null) open.put(e.app, pages = new HashSet<>());
                if (pages.isEmpty() && !leaveOut.contains(e.app)) {
                    since.put(e.app, at);
                    if (lit < 0) lit = at;
                    if (e.at >= from && !e.app.equals(last)) of(s, e.app)[1]++;
                }
                pages.add(e.page);
                last = e.app;
            } else if (e.type == PAUSED || e.type == STOPPED) {
                Set<String> pages = open.get(e.app);
                if (pages != null && pages.remove(e.page) && pages.isEmpty()) close(s, since, e.app, at);
            } else if (e.type == SCREEN_OFF || e.type == SHUTDOWN || e.type == STARTUP) {
                for (String app : new HashSet<>(since.keySet())) close(s, since, app, at);
                open.clear();
                if (e.type != SCREEN_OFF) last = "";
            } else if (e.type == UNLOCKED && e.at >= from) s.unlocks++;
            if (since.isEmpty() && lit >= 0) { s.on += at - lit; lit = -1; }
        }
        for (String app : new HashSet<>(since.keySet())) close(s, since, app, to);
        if (lit >= 0) s.on += to - lit;
        return s;
    }

    private static long[] of(Screen s, String app) {
        long[] a = s.apps.get(app);
        if (a == null) s.apps.put(app, a = new long[2]);
        return a;
    }

    private static void close(Screen s, Map<String, Long> since, String app, long at) {
        Long a = since.remove(app);
        if (a != null) of(s, app)[0] += Math.max(0, at - a);
    }
}
