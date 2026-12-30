"""
modules/soteria/guide.py

What to set by hand where no program may do it: Android, iPhone and iPad, a TV, the router, and a computer without the
companion. Each point says where the setting is. What Hestia can measure itself is measured; the rest you tick off.
"""
from __future__ import annotations

from typing import Any


def _p(id: str, title: str, area: str, why: str, how: str, weight: int = 2, strict: bool = False) -> dict:
    """One point of a guide.

    Args:
        id (str): Its id.
        title (str): What should be so.
        area (str): One of ``core.shield.AREAS``.
        why (str): Why it matters.
        how (str): Where to set it.
        weight (int): How much it counts. Defaults to ``2``.
        strict (bool): Belongs to "maximum". Defaults to ``False``.

    Returns:
        dict: The point.
    """
    return {"id": id, "title": title, "area": area, "why": why, "how": how, "weight": weight, "strict": strict, "auto": False, "admin": False, "restart": False, "note": ""}


ANDROID = (
    _p("lock", "A PIN of six digits or more, or a password", "hardware", "It also encrypts everything on the phone.", "Settings, Security & privacy, Device unlock (on OnePlus: Password & security, Lock screen password). Don't use a pattern.", 3),
    _p("patch", "The security update is less than three months old", "software", "Most attacks use holes that are already fixed.", "Settings, About device, tap the version at the top (or System & updates, Software update). Also Settings, Security & privacy, System & updates, Google Play system update.", 3),
    _p("play", "Google Play Protect is on", "malware", "It checks every app, also those you install yourself.", "Play Store, your picture, Play Protect, the wheel: both switches on.", 3),
    _p("sources", "Every app comes from a store", "malware", "Most phone malware arrives as an APK from a website or a chat.", "Remove the apps you don't know. Settings, Apps, Special app access, Install unknown apps: Not allowed for browsers and messengers.", 3),
    _p("access", "No unknown app may read and control the screen", "malware", "Banking trojans ask for the Accessibility right; with it they see and press everything.", "Settings, Accessibility & convenience, Accessibility, Downloaded apps: switch off what you don't know.", 3),
    _p("admins", "No unknown app is a device administrator", "malware", "Spyware uses this so that it can't be removed.", "Settings, Password & security, System security, Device admin apps: switch off what you don't know.", 3),
    _p("adb", "USB debugging is off", "hardware", "With it, a computer or a charging point can control the phone.", "Settings, System & updates, Developer options: USB debugging and Wireless debugging off.", 3),
    _p("dns", "The phone uses the filter of your home", "privacy", "A fixed private DNS server goes around the blocking of ads and telemetry.", "Settings, Connection & sharing, Private DNS: Auto."),
    _p("find", "Find my device and theft protection are on", "hardware", "You can lock and erase a stolen phone, and it locks itself when snatched.", "Settings, Google, All services, Personal & device safety: Find Hub and Theft protection, all switches on.", 3),
    _p("simpin", "The SIM has a PIN", "network", "A thief can't put your SIM in another phone and receive your bank's codes.", "Settings, Password & security, System security, SIM lock. The first PIN is on the SIM's card; three wrong ones block it."),
    _p("twog", "2G is off", "network", "Fake mobile towers use 2G because it isn't protected.", "Settings, Mobile network, your SIM, Allow 2G: off, if your phone shows it.", 1),
    _p("rights", "Apps have only the rights they need", "privacy", "A torch doesn't need your contacts.", "Settings, Security & privacy, Permission manager: look through Location, Microphone, Camera, Contacts and SMS."),
    _p("adid", "The advertising number is deleted", "privacy", "It links what you do in different apps.", "Settings, Google, All services, Ads: Delete advertising ID."),
    _p("maker", "The maker gets no usage data", "privacy", "OnePlus collects usage data unless you say no.", "Settings, Password & security (or Privacy), User Experience Programme and personalised ads: off. Settings, Google, Usage & diagnostics: off."),
    _p("account", "Your Google account uses a passkey or two steps", "software", "Whoever has the account has the phone's backup, mail and photos.", "myaccount.google.com, Security: Passkeys, 2-Step Verification, and look through Your devices.", 3),
    _p("lockscreen", "The lock screen shows no message contents", "privacy", "Codes from your bank are readable without unlocking.", "Settings, Notification & status bar, Lock screen notifications: hide content.", 1),
    _p("advanced", "Advanced Protection is on", "software", "Android 16 can close many ways in at once. It also refuses apps from outside the Play Store, so install Hestia's own app first.", "Settings, Security & privacy, Advanced Protection.", 1, True),
)
APPLE = (
    _p("lock", "A six-digit code or a password, with Face ID or Touch ID", "hardware", "It also encrypts everything on it.", "Settings, Face ID & Passcode.", 3),
    _p("patch", "iOS updates itself", "software", "Most attacks use holes that are already fixed.", "Settings, General, Software Update, Automatic Updates: all on, with Security Responses.", 3),
    _p("find", "Find My and Stolen Device Protection are on", "hardware", "A thief who saw your code still can't take over the account.", "Settings, your name, Find My. Settings, Face ID & Passcode, Stolen Device Protection: On (iPhone).", 3),
    _p("account", "The Apple account uses two factors, and you know its devices", "software", "Whoever has the account has your backups.", "Settings, your name: Sign-In & Security; then look through the devices at the bottom.", 3),
    _p("cloud", "Advanced Data Protection is on", "privacy", "Then not even Apple can read your iCloud.", "Settings, your name, iCloud, Advanced Data Protection. Write the recovery key down first.", 1, True),
    _p("track", "Apps may not ask to track you", "privacy", "They get no advertising number.", "Settings, Privacy & Security, Tracking: off. Apple Advertising: Personalised Ads off."),
    _p("reports", "Usage data isn't shared", "privacy", "What you do stays on the device.", "Settings, Privacy & Security, Analytics & Improvements: all off."),
    _p("profiles", "There is no unknown profile", "malware", "A profile can reroute all traffic and read it.", "Settings, General, VPN & Device Management: remove what you don't know.", 3),
    _p("safety", "Nobody else has access", "privacy", "Shows who can see your location, photos and passwords.", "Settings, Privacy & Security, Safety Check."),
    _p("simpin", "The SIM has a PIN", "network", "A thief can't receive your bank's codes.", "Settings, Mobile Service, SIM PIN.", 1),
    _p("usb", "Accessories need the unlocked device", "hardware", "Boxes that break into phones use the cable.", "Settings, Face ID & Passcode, Accessories: off.", 1),
    _p("lockdown", "Lockdown Mode is on", "software", "For people who are targeted personally. Many websites and calls work less well.", "Settings, Privacy & Security, Lockdown Mode.", 1, True),
)
TV = (
    _p("patch", "The TV updates itself", "software", "TVs are rarely updated and always online.", "The TV's settings, Support or System, Software update: automatic.", 3),
    _p("watching", "The TV doesn't watch what you watch", "privacy", "Most TVs recognise what is on the screen and sell that (\"viewing information\", ACR, Live Plus, Samba).", "The TV's settings, Privacy or Terms: viewing information, interest-based ads and voice recording off.", 3),
    _p("debug", "Developer mode and ADB are off", "hardware", "Anyone on the Wi-Fi could install apps.", "Settings, Device preferences, Developer options: off.", 3),
    _p("apps", "Every app comes from the TV's store", "malware", "Free film apps from websites often turn a TV into part of a botnet.", "Remove what you didn't get from the store.", 3),
    _p("guest", "The TV is in the guest Wi-Fi", "network", "A broken TV then can't reach your computers. Hestia's TV page needs the same network as Hestia, so leave this out if you use it.", "Connect the TV to the router's guest network.", 1, True),
)
COMPUTER = (
    _p("companion", "Hestia's companion runs here", "software", "Then Soteria can check this computer and, after your yes, change settings.", "On that computer: get it from Hestia's Devices page, then run \"python hestia_companion.py allow security\".", 3),
)
ROUTER = (
    _p("password", "The router has its own administrator password", "network", "The one on the sticker or \"admin\" is the first an attacker tries. It isn't the Wi-Fi password.", "Open the router's address in a browser, sign in, then Administration or Management, Password.", 3),
    _p("firmware", "The router's software is up to date", "software", "Routers are attacked directly from the internet.", "In the router: Administration or System, Firmware upgrade; switch on automatic updates. If the maker stopped updating it, replace it.", 3),
    _p("wifi", "The Wi-Fi uses WPA3 or WPA2", "network", "Anything older is broken in minutes.", "In the router: Wireless, Security: WPA2/WPA3 (AES), with a password of 14 characters or more.", 3),
    _p("wps", "WPS is off", "network", "Its eight-digit number can be guessed.", "In the router: Wireless, WPS: off."),
    _p("upnp", "Programs can't open the router to the internet (UPnP)", "network", "Malware uses it to let its friends in. Some games then need a port you open yourself.", "In the router: Advanced or NAT, UPnP: off."),
    _p("remote", "The router can't be managed from the internet", "network", "Only from inside your home.", "In the router: Administration, Remote management: off.", 3),
    _p("forwards", "No ports are forwarded that you don't need", "network", "Each one is a door from the internet into a device.", "In the router: NAT, Port forwarding: delete what you don't know. The only one Soteria's VPN needs is its own.", 3),
    _p("guests", "Visitors and smart devices use a guest network", "network", "A cheap camera that gets taken over can't reach your computers.", "In the router: Guest network: on, with \"access to the local network\" off.", 1),
    _p("doors", "No device in the house has a dangerous door open", "network", "Telnet, Android debugging and open databases are how home devices are taken over.", "Say \"scan my network\" to see which device it is, then switch that service off there."),
    _p("filter", "All devices use Soteria's filter", "privacy", "Blocks ads, trackers, telemetry and malware sites for every device in the house.", "Say \"block ads on my wifi\", then set the router as described there.", 3),
)


MOBILE = (
    _p("platform", "Identify the operating system", "hardware",
       "The settings depend on the operating system.",
       "Open Settings and check About. Select Android, iOS or iPadOS before continuing."),
)
def points(kind: str, platform: str = "") -> tuple[str, tuple[dict, ...]]:
    """The guide for a device.

    Args:
        kind (str): Its kind, such as ``phone``; ``router`` for the home network.
        platform (str): What it runs on. Defaults to ``''``.

    Returns:
        tuple[str, tuple[dict, ...]]: The guide's name and its points.
    """
    p = (platform or "").lower()
    if kind == "router":
        return "router", ROUTER
    if kind == "tv":
        return "tv", TV
    if any(w in p for w in ("iphone", "ipad", "ios", "ipados")):
        return "apple", APPLE
    if "android" in p:
        return "android", ANDROID
    if kind in ("phone", "tablet"):
        return "mobile", MOBILE
    return "computer", COMPUTER


def table(name: str) -> dict[str, Any]:
    """A guide's points by id.

    Args:
        name (str): The guide.

    Returns:
        dict[str, Any]: The points.
    """
    return {p["id"]: p for p in {"mobile": MOBILE, "android": ANDROID, "apple": APPLE, "tv": TV, "router": ROUTER, "computer": COMPUTER}.get(name, ())}
