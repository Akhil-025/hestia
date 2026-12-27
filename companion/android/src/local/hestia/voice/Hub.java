package local.hestia.voice;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;

/** Talks to the computer Hestia runs on. */
final class Hub {
    /** The hub refused, with a sentence that says why. */
    static final class Refused extends IOException {
        final int code;

        Refused(int code, String why) { super(why); this.code = code; }
    }

    final String address, key;

    Hub(String address, String key) {
        String a = address.trim().replaceAll("/+$", "");
        this.address = a.startsWith("http://") || a.startsWith("https://") ? a : "http://" + a;
        this.key = key;
    }

    /** Send a request and read the answer; a null body asks with GET. */
    String call(String path, String type, byte[] body, int seconds) throws IOException {
        HttpURLConnection c = (HttpURLConnection) new URL(address + path).openConnection();
        try {
            c.setConnectTimeout(8000);
            c.setReadTimeout(seconds * 1000);
            c.setInstanceFollowRedirects(false);
            c.setRequestProperty("User-Agent", "HestiaVoice/1 (Android; Mobile)");
            if (!key.isEmpty()) c.setRequestProperty("Authorization", "Bearer " + key);
            if (body != null) {
                c.setDoOutput(true);
                c.setFixedLengthStreamingMode(body.length);
                c.setRequestProperty("Content-Type", type);
                c.getOutputStream().write(body);
            }
            int code = c.getResponseCode();
            String text = read(code < 400 ? c.getInputStream() : c.getErrorStream());
            if (code != 200) throw new Refused(code, reason(text, code));
            return text;
        } finally {
            c.disconnect();
        }
    }

    String json(String path, String body, int seconds) throws IOException {
        return call(path, "application/json", body.getBytes(StandardCharsets.UTF_8), seconds);
    }

    private static String reason(String text, int code) {
        java.util.regex.Matcher m = java.util.regex.Pattern.compile("\"error\"\\s*:\\s*\"((?:[^\"\\\\]|\\\\.)*)\"").matcher(text);
        return m.find() ? m.group(1).replace("\\\"", "\"") : "Hestia answered " + code;
    }

    private static String read(InputStream in) throws IOException {
        if (in == null) return "";
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] b = new byte[8192];
        for (int k; (k = in.read(b)) > 0; ) {
            out.write(b, 0, k);
            if (out.size() > 4_000_000) throw new IOException("The answer is too long");
        }
        return new String(out.toByteArray(), StandardCharsets.UTF_8);
    }
}
