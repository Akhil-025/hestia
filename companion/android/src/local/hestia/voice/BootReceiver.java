package local.hestia.voice;

import android.app.Notification;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;

/** After a restart Android gives no app the microphone until you touch it, so this asks for one tap. */
public final class BootReceiver extends BroadcastReceiver {
    @Override public void onReceive(Context c, Intent i) {
        if (Intent.ACTION_BOOT_COMPLETED.equals(i.getAction())) Phone.schedule(c);
        if (!Intent.ACTION_BOOT_COMPLETED.equals(i.getAction()) || !ListenService.prefs(c).getBoolean("on", false)) return;
        Notification n = ListenService.builder(c, "news", "Messages", 4).setSmallIcon(R.drawable.ic_flame).setContentTitle("Hestia").setContentText("Tap to listen for \"Hey Hestia\" again").setAutoCancel(true)
            .setContentIntent(PendingIntent.getActivity(c, 5, new Intent(c, TalkActivity.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK), ListenService.immutable())).build();
        ((NotificationManager) c.getSystemService(Context.NOTIFICATION_SERVICE)).notify(2, n);
    }
}
