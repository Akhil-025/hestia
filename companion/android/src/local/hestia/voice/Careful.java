package local.hestia.voice;

import java.util.Locale;
import java.util.regex.Pattern;

/** What Hestia's hands never touch on this phone, whatever the hub asks. Plain Java, so that it can be tested without a phone. */
final class Careful {
    private static final Pattern MONEY = Pattern.compile("bank|wallet|paytm|phonepe|razorpay|paypal|paisa|bhim|(?:^|[^a-z])cred(?:$|[^a-z])|zerodha|groww|upstox|coinbase|binance|metamask|hdfc|icici|kotak|yono|"
        + "(?:^|[^a-z])(?:g|google |samsung |amazon )?pay(?:$|[^a-z])|(?:^|[^a-z])(?:upi|sbi)(?:$|[^a-z])");
    private static final Pattern SECRET = Pattern.compile("password|passkey|authenticator|bitwarden|1password|onepassword|lastpass|keepass|dashlane|protonpass|vault");
    private static final Pattern SYSTEM = Pattern.compile("packageinstaller|permissioncontroller|securitypermission|com\\.android\\.settings|com\\.android\\.vending");

    private Careful() { }

    /** Why an app is left alone; null when it may be used. */
    static String no(String id, String label) {
        String both = (id + " " + label).toLowerCase(Locale.ROOT);
        if (MONEY.matcher(both).find()) return label + " is about money, so I keep my hands off it. That part is yours.";
        if (SECRET.matcher(both).find()) return label + " is about passwords, so I keep my hands off it.";
        if (SYSTEM.matcher(id.toLowerCase(Locale.ROOT)).find()) return "I don't change settings, permissions or installed apps on the phone. Please do that yourself.";
        return null;
    }

    /** What kind of thing a view is, from its class and what it can do. */
    static String kind(String view, boolean editable, boolean clickable, boolean checkable, boolean scrollable) {
        String v = view == null ? "" : view.substring(view.lastIndexOf('.') + 1);
        if (editable || v.equals("EditText")) return "field";
        if (checkable) return "check";
        if (v.contains("Tab") && clickable) return "tab";
        if (clickable || v.endsWith("Button")) return "button";
        return "text";
    }

    /** Words on one line, not too long. */
    static String line(CharSequence s, int most) {
        if (s == null) return "";
        String t = s.toString().replaceAll("\\s+", " ").trim();
        return t.length() > most ? t.substring(0, most) : t;
    }
}
