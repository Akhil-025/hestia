package local.hestia.voice;

import android.annotation.TargetApi;
import android.content.Context;
import android.content.pm.PackageManager;
import android.health.connect.AggregateRecordsRequest;
import android.health.connect.AggregateRecordsResponse;
import android.health.connect.HealthConnectException;
import android.health.connect.HealthConnectManager;
import android.health.connect.LocalTimeRangeFilter;
import android.health.connect.datatypes.AggregationType;
import android.health.connect.datatypes.DistanceRecord;
import android.health.connect.datatypes.ExerciseSessionRecord;
import android.health.connect.datatypes.HeartRateRecord;
import android.health.connect.datatypes.HydrationRecord;
import android.health.connect.datatypes.RestingHeartRateRecord;
import android.health.connect.datatypes.SleepSessionRecord;
import android.health.connect.datatypes.StepsRecord;
import android.health.connect.datatypes.TotalCaloriesBurnedRecord;
import android.health.connect.datatypes.WeightRecord;
import android.health.connect.datatypes.units.Energy;
import android.health.connect.datatypes.units.Length;
import android.health.connect.datatypes.units.Mass;
import android.health.connect.datatypes.units.Volume;
import android.os.OutcomeReceiver;

import org.json.JSONException;
import org.json.JSONObject;

import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executor;
import java.util.concurrent.TimeUnit;

/** Reads Health Connect, where OHealth, Google Fit, Samsung Health and most watches put what they measure. Android 14 or newer. */
@TargetApi(34)
final class Health {
    private static final String P = "android.permission.health.READ_";
    static final String[] ALL = {P + "STEPS", P + "DISTANCE", P + "TOTAL_CALORIES_BURNED", P + "EXERCISE", P + "SLEEP", P + "HEART_RATE", P + "RESTING_HEART_RATE", P + "WEIGHT", P + "HYDRATION", P + "HEALTH_DATA_IN_BACKGROUND"};
    private final HealthConnectManager m;
    private final Context c;

    Health(Context c) { this.c = c; m = (HealthConnectManager) c.getSystemService(Context.HEALTHCONNECT_SERVICE); }

    static boolean any(Context c) {
        for (String p : ALL) if (!p.endsWith("BACKGROUND") && c.checkSelfPermission(p) == PackageManager.PERMISSION_GRANTED) return true;
        return false;
    }

    private boolean may(String what) { return c.checkSelfPermission(P + what) == PackageManager.PERMISSION_GRANTED; }

    /** Add what is known about a day. Sleep belongs to the day you wake up on. */
    void day(LocalDate d, JSONObject out) throws JSONException {
        if (m == null) return;
        LocalDateTime a = d.atStartOfDay(), b = d.plusDays(1).atStartOfDay();
        if (may("STEPS")) put(out, "steps", num(ask(StepsRecord.STEPS_COUNT_TOTAL, a, b), 1));
        if (may("DISTANCE")) { Length l = ask(DistanceRecord.DISTANCE_TOTAL, a, b); if (l != null) put(out, "distance_km", l.getInMeters() / 1000); }
        if (may("TOTAL_CALORIES_BURNED")) { Energy e = ask(TotalCaloriesBurnedRecord.ENERGY_TOTAL, a, b); if (e != null) put(out, "calories", e.getInCalories() / 1000); }
        if (may("EXERCISE")) put(out, "workout_minutes", num(ask(ExerciseSessionRecord.EXERCISE_DURATION_TOTAL, a, b), 60000));
        if (may("SLEEP")) put(out, "sleep_hours", num(ask(SleepSessionRecord.SLEEP_DURATION_TOTAL, a.minusHours(6), a.plusHours(18)), 3600000));
        if (may("HEART_RATE")) {
            put(out, "heart_avg", num(ask(HeartRateRecord.BPM_AVG, a, b), 1));
            put(out, "heart_low", num(ask(HeartRateRecord.BPM_MIN, a, b), 1));
            put(out, "heart_high", num(ask(HeartRateRecord.BPM_MAX, a, b), 1));
        }
        if (may("RESTING_HEART_RATE")) put(out, "resting_heart", num(ask(RestingHeartRateRecord.BPM_AVG, a, b), 1));
        if (may("WEIGHT")) { Mass w = ask(WeightRecord.WEIGHT_AVG, a, b); if (w != null) put(out, "weight_kg", w.getInGrams() / 1000); }
        if (may("HYDRATION")) { Volume v = ask(HydrationRecord.VOLUME_TOTAL, a, b); if (v != null) put(out, "water_ml", v.getInLiters() * 1000); }
    }

    private static Double num(Long v, double unit) { return v == null ? null : v / unit; }

    private static void put(JSONObject out, String k, Double v) throws JSONException { if (v != null && v > 0) out.put(k, Math.round(v * 100) / 100.0); }

    private <T> T ask(final AggregationType<T> what, LocalDateTime a, LocalDateTime b) {
        final Object[] box = new Object[1];
        final CountDownLatch done = new CountDownLatch(1);
        try {
            AggregateRecordsRequest<T> r = new AggregateRecordsRequest.Builder<T>(new LocalTimeRangeFilter.Builder().setStartTime(a).setEndTime(b).build()).addAggregationType(what).build();
            m.aggregate(r, new Executor() { @Override public void execute(Runnable x) { x.run(); } }, new OutcomeReceiver<AggregateRecordsResponse<T>, HealthConnectException>() {
                @Override public void onResult(AggregateRecordsResponse<T> x) { box[0] = x.get(what); done.countDown(); }
                @Override public void onError(HealthConnectException e) { done.countDown(); }
            });
            done.await(8, TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } catch (RuntimeException e) { /* not allowed in the background, or this phone has no Health Connect: the rest still goes */ }
        @SuppressWarnings("unchecked") T v = (T) box[0];
        return v;
    }
}
