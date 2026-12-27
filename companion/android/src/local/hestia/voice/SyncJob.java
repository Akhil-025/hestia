package local.hestia.voice;

import android.app.job.JobParameters;
import android.app.job.JobService;

/** Android starts this every quarter of an hour, also while the app is closed. */
public final class SyncJob extends JobService {
    @Override public boolean onStartJob(final JobParameters p) {
        new Thread(new Runnable() { @Override public void run() {
            try { Phone.send(SyncJob.this); } catch (Exception e) { android.util.Log.w("Hestia", "Not sent; it goes with the next one", e); }
            jobFinished(p, false);
        } }, "hestia-sync").start();
        return true;
    }

    @Override public boolean onStopJob(JobParameters p) { return false; }
}
