package local.hestia.voice;

import android.app.Activity;
import android.content.Intent;
import android.os.Bundle;

/** Opened by the assistant button, a headset or the notification after a restart: starts listening and steps aside. */
public final class TalkActivity extends Activity {
    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        if (ListenService.prefs(this).getString("key", "").isEmpty()) startActivity(new Intent(this, MainActivity.class));
        else {
            ListenService.prefs(this).edit().putBoolean("on", true).apply();
            ListenService.start(this, ListenService.TALK);
        }
        finish();
    }
}
