"""
modules/aeolus/tv_skills.py

The television: play, pause, volume, inputs, apps and the buttons of its remote, through Home Assistant.

A command goes to a television or to nothing: it never falls back to this computer's volume or screen. What the television's integration
says it can do decides, and "done" means that the hub reports the new state. Buttons and most apps report nothing back, so for those the
answer is that it was sent.
"""
from __future__ import annotations

import re
import time
from typing import Any, Optional

from core.skills import Skills, listed
from modules.aeolus.bridge import Device, HomeError

SKILLS = Skills("aeolus")
_TV = r"(?:the |my |our )?(?:(?P<room>(?:(?!(?:on|in|at|of|the|my|a|it)\b)[\w']+)(?: (?!(?:on|in|at|of|the|my|a|it)\b)[\w']+)?) )?(?:android |smart |sony )?(?:tv|telly|television|bravia)(?: (?:in|of) (?:the )?(?P<room2>[\w' ]+))?"
_ON = rf"(?: (?:on|of|at) {_TV})"
#: Home Assistant's numbers for what a media player can do.
_CAN = {"pause": 1, "seek": 2, "volume": 4, "mute": 8, "previous": 16, "next": 32, "step": 1024, "source": 2048, "stop": 4096, "play": 16384, "open": 512}
_WORD = {"pause": "pause", "seek": "jump to a time", "volume": "set a volume", "mute": "mute", "previous": "go back a track", "next": "skip", "step": "change the volume step by step", "source": "choose an input", "stop": "stop", "play": "play", "open": "open an app"}
#: Button -> its name for the Android TV remote, and for Sony's own integration.
_KEYS = {"home": ("HOME", "Home"), "back": ("BACK", "Return"), "up": ("DPAD_UP", "Up"), "down": ("DPAD_DOWN", "Down"), "left": ("DPAD_LEFT", "Left"), "right": ("DPAD_RIGHT", "Right"),
         "ok": ("DPAD_CENTER", "Confirm"), "select": ("DPAD_CENTER", "Confirm"), "enter": ("DPAD_CENTER", "Confirm"), "menu": ("MENU", "Options"), "channel up": ("CHANNEL_UP", "ChannelUp"), "channel down": ("CHANNEL_DOWN", "ChannelDown")}
_APPS = {"netflix": "com.netflix.ninja", "youtube": "com.google.android.youtube.tv", "prime video": "com.amazon.amazonvideo.livingroom", "amazon prime": "com.amazon.amazonvideo.livingroom",
         "hotstar": "in.startv.hotstar", "jiohotstar": "in.startv.hotstar", "spotify": "com.spotify.tv.android", "sony liv": "com.sonyliv", "zee5": "com.graymatrix.did"}
_BUTTONS = "|".join(sorted(_KEYS, key=len, reverse=True))


def _is_tv(d: Device) -> bool:
    """Whether a media player is a television rather than a speaker.

    Args:
        d (Device): The device.

    Returns:
        bool: True if so.
    """
    return d.kind == "media" and (d.cls == "tv" or bool(re.search(r"\b(?:tv|television|bravia)\b", f"{d.name} {d.model}", re.I)))


def _television(ae: Any, m: dict) -> tuple[Device, list[Device]]:
    """The television that is meant.

    Args:
        ae (Any): Aeolus.
        m (dict): ``room`` or ``room2``.

    Returns:
        tuple[Device, list[Device]]: The television and all devices.

    Raises:
        ValueError: When there is none, it isn't clear which, you may not use it, or it is offline.
    """
    try:
        devices = ae.devices()
    except HomeError as exc:
        raise ValueError(str(exc)) from exc
    tvs = [d for d in devices if _is_tv(d) and not d.id.startswith("own.")]
    if not tvs:
        raise ValueError("No television is connected to your house. In Home Assistant add \"Android TV Remote\" (and \"Sony Bravia TV\" for a Sony), then ask me again. I didn't touch this computer instead")
    room = (m.get("room") or m.get("room2") or "").lower().strip()
    hit = [d for d in tvs if room in f"{d.room} {d.name}".lower()] if room else tvs
    if not hit:
        raise ValueError(f"I know no television in \"{room}\". I have {listed([d.name for d in tvs])}")
    names = {(d.name.lower(), d.room.lower()) for d in hit}
    if len({r for _, r in names}) > 1 or len(names) > 1 and not all(r for _, r in names):
        raise ValueError(f"Which one: {listed([d.name + (f' ({d.room})' if d.room else '') for d in hit])}? Say its room or name")
    limits = ae._limited()
    if limits is not None and ("media" not in limits["kinds"] or limits["homes"] and ae.home not in limits["homes"]):
        raise ValueError("You weren't given access to the television")
    up = [d for d in hit if d.online]
    if not up:
        raise ValueError(f"{hit[0].name} is offline, so I sent nothing")
    # One set can appear twice, once for each integration: take the entry that can do most.
    return max(up, key=lambda d: bin(int(d.attrs.get("supported_features") or 0)).count("1")), devices


def _need(d: Device, what: str) -> None:
    """Refuse what the television's integration can't do.

    Args:
        d (Device): The television.
        what (str): Of ``_CAN``.

    Raises:
        ValueError: When it can't, with what it can.
    """
    have = int(d.attrs.get("supported_features") or 0)
    if not have & _CAN[what]:
        can = [w for k, w in _WORD.items() if have & _CAN[k]]
        raise ValueError(f"{d.name} doesn't let me {_WORD[what]}" + (f". It lets me {listed(can)}" if can else ". Is it switched on? A television that is off usually offers nothing"))


def _after(ae: Any, d: Device, right: Any) -> Optional[Device]:
    """Look at the television again until it shows what was asked.

    Args:
        ae (Any): Aeolus.
        d (Device): The television.
        right (Any): Says whether a new state is the wanted one.

    Returns:
        Optional[Device]: The television in the wanted state, or None when it never showed it.
    """
    for pause in (0.4, 1.0, 2.0):
        time.sleep(pause)
        try:
            now = next((x for x in ae.devices() if x.id == d.id), None)
        except HomeError:
            return None
        if now is not None and right(now):
            return now
    return None


def _level(d: Device) -> Optional[int]:
    """The volume in percent.

    Args:
        d (Device): The television.

    Returns:
        Optional[int]: The volume, or None when it doesn't say.
    """
    v = d.attrs.get("volume_level")
    return round(float(v) * 100) if v is not None else None


def _say(ok: Any, done: str, name: str) -> tuple[str, dict]:
    """An answer that says no more than the television confirmed.

    Args:
        ok (Any): Whether the new state was seen.
        done (str): What to say then.
        name (str): The television's name.

    Returns:
        tuple[str, dict]: The words and their status.
    """
    return (done, {"status": "done"}) if ok else (f"I sent that to {name}, but it hasn't confirmed it. Look at the screen before you ask again.", {"status": "unknown"})


@SKILLS.add("aeolus_tv",
            rf"(?P<do>pause|play|resume|stop|mute|unmute) {_TV}",
            rf"(?P<do2>pause|play|resume|stop|skip|next|previous|mute|unmute)(?: it| this| that| the (?:film|movie|show|video|song))?{_ON}",
            rf"(?:set |change |turn |put )?(?:the )?{_TV}(?:'s)? volume (?:to |at )?(?P<v>\d{{1,3}}) ?(?:%|percent)?",
            rf"(?:set|change|turn|put) (?:the )?volume{_ON} (?:to |at )?(?P<v2>\d{{1,3}}) ?(?:%|percent)?",
            rf"(?:turn |make )?(?:the )?{_TV}(?:'s)?(?: volume)? (?P<s>up|down|louder|quieter|softer)",
            rf"(?:turn )?(?:the )?volume (?P<s2>up|down){_ON}",
            rf"turn (?P<s3>up|down) (?:the )?volume{_ON}",
            rf"turn (?P<s4>up|down) {_TV}(?: volume)?",
            rf"(?:switch|change|set|put) {_TV} (?:to |on |onto )(?:the )?(?:input |source )?(?P<i>(?!on$|off$|\d+ ?%?$)[\w .+-]+)",
            rf"(?:open|launch|start|play|put on|show me) (?P<a>(?!my |the |a )[\w .+-]+?){_ON}",
            rf"(?:press |hit |push |go )(?:the )?(?P<k>{_BUTTONS})(?: (?:button|key))?(?: (?P<t>\d|two|three|four|five) times)?{_ON}",
            rf"(?P<c>next|previous) channel(?:{_ON})?",
            rf"channel (?P<c2>up|down)(?:{_ON})?",
            rf"(?:go |skip |jump )(?P<j>forward|back|ahead)(?: by)? (?P<n>\d{{1,3}}) (?P<u>seconds?|minutes?){_ON}",
            rf"(?P<q>what(?:'s| is) (?:playing |on )?(?:on )?|is anything playing on |status of |what can i do with ){_TV}")
def tv(ae: Any, text: str, m: dict) -> tuple[str, dict]:
    """Control the television: play, pause, skip, volume, mute, inputs, apps, channels and the buttons of its remote.

    Say, for example: "pause the tv".

    Args:
        ae (Any): Aeolus.
        text (str): The request.
        m (dict): What to do and on which television.

    Returns:
        tuple[str, dict]: What the television confirmed, or that it was only sent.

    Raises:
        ValueError: When there is no such television or it can't do that.
    """
    if not any(m.get(k) for k in ("do", "do2", "v", "v2", "s", "s2", "s3", "s4", "i", "a", "k", "c", "c2", "j", "q")):
        raise ValueError("Say, for example, \"pause the tv\", \"tv volume 20\", \"open netflix on the tv\" or \"press home on the tv\"")
    d, devices = _television(ae, m)
    hub = ae.hubs[ae.home]

    def send(service: str, target: str = "", **values: Any) -> None:
        """Ask the hub.

        Args:
            service (str): Such as ``media_player.media_pause``.
            target (str): The device; the television when empty. Defaults to ``''``.
            **values (Any): Its details.

        Raises:
            ValueError: When the hub refuses or can't be reached.
        """
        try:
            hub.call(service, target or d.id, values or None)
        except HomeError as exc:
            raise ValueError(str(exc)) from exc

    if m.get("q"):
        a, vol = d.attrs, _level(d)
        what = " - ".join(str(x) for x in (a.get("media_title"), a.get("app_name") or a.get("source")) if x)
        have = int(a.get("supported_features") or 0)
        return (f"{d.name} is {d.state}" + (f": {what}" if what else "") + (f", volume {vol} %" if vol is not None else "") + f". I can {listed([w for k, w in _WORD.items() if have & _CAN[k]]) or 'only switch it on and off'}.",
                {"state": d.state, "volume": vol, "sources": a.get("source_list") or []})
    if do := (m.get("do") or m.get("do2") or "").lower():
        if do in ("mute", "unmute"):
            _need(d, "mute")
            send("media_player.volume_mute", is_volume_muted=do == "mute")
            return _say(_after(ae, d, lambda x: bool(x.attrs.get("is_volume_muted")) == (do == "mute")), f"{d.name} is {'muted' if do == 'mute' else 'no longer muted'}.", d.name)
        if do in ("skip", "next", "previous"):
            what = "previous" if do == "previous" else "next"
            _need(d, what)
            was = d.attrs.get("media_title")
            send(f"media_player.media_{what}_track")
            now = _after(ae, d, lambda x: x.attrs.get("media_title") != was) if was else None
            return _say(now, f"{d.name} went to the {what} one" + (f": {now.attrs.get('media_title')}." if now and now.attrs.get("media_title") else "."), d.name)
        what = {"resume": "play"}.get(do, do)
        _need(d, what)
        send(f"media_player.media_{what}")
        want = {"play": ("playing", "buffering"), "pause": ("paused",), "stop": ("idle", "off", "standby", "on")}[what]
        return _say(_after(ae, d, lambda x: x.state in want), f"{d.name} is {'playing' if what == 'play' else 'paused' if what == 'pause' else 'stopped'}.", d.name)
    if v := m.get("v") or m.get("v2"):
        n = int(v)
        if n > 100:
            raise ValueError("The volume goes from 0 to 100")
        _need(d, "volume")
        send("media_player.volume_set", volume_level=n / 100)
        return _say(_after(ae, d, lambda x: _level(x) is not None and abs(_level(x) - n) <= 1), f"{d.name}'s volume is {n} %. This computer's volume is unchanged.", d.name)
    if s := (m.get("s") or m.get("s2") or m.get("s3") or m.get("s4") or "").lower():
        up, was = s in ("up", "louder"), _level(d)
        if int(d.attrs.get("supported_features") or 0) & _CAN["volume"] and was is not None:
            n = max(0, min(100, was + (5 if up else -5)))
            send("media_player.volume_set", volume_level=n / 100)
            return _say(_after(ae, d, lambda x: _level(x) is not None and abs(_level(x) - n) <= 1), f"{d.name}'s volume is {n} %, from {was} %.", d.name)
        _need(d, "step")
        send(f"media_player.volume_{'up' if up else 'down'}")
        return _say(was is not None and _after(ae, d, lambda x: _level(x) != was), f"{d.name} is {'louder' if up else 'quieter'}.", d.name)
    if j := m.get("j"):
        _need(d, "seek")
        at = d.attrs.get("media_position")
        if at is None:
            raise ValueError(f"{d.name} doesn't say where it is in the film, so I can't jump from there")
        new = max(0.0, float(at) + float(m["n"]) * (60 if m["u"].startswith("m") else 1) * (-1 if j == "back" else 1))
        send("media_player.media_seek", seek_position=new)
        return _say(None, "", d.name)
    remotes = [x for x in devices if x.kind == "remote" and x.online and (x.room and x.room == d.room or x.name.lower() in d.name.lower() or d.name.lower() in x.name.lower())]
    remotes = remotes or ([x for x in devices if x.kind == "remote" and x.online] if sum(_is_tv(x) for x in devices) == 1 and sum(x.kind == "remote" for x in devices) == 1 else [])
    key = (m.get("k") or "").lower() or ("channel " + {"next": "up", "previous": "down"}.get(c, c) if (c := (m.get("c") or m.get("c2") or "").lower()) else "")
    if key:
        if not remotes:
            raise ValueError(f"I have no remote for {d.name}. Add \"Android TV Remote\" in Home Assistant")
        r = remotes[0]
        sony = "bravia" in f"{r.id} {r.model}".lower() and "android" not in r.id
        times = {"two": 2, "three": 3, "four": 4, "five": 5}.get(m.get("t", ""), int(m["t"]) if str(m.get("t", "")).isdigit() else 1)
        send("remote.send_command", r.id, command=[_KEYS[key][sony]] * max(1, min(9, times)))
        return f"I pressed {key} on {d.name}'s remote. It doesn't report back, so look at the screen.", {"status": "sent"}
    want = (m.get("i") or m.get("a") or "").strip()
    sources = [str(x) for x in d.attrs.get("source_list") or []]
    plain = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())                        # noqa: E731
    hit = next((x for x in sources if plain(x) == plain(want)), None) or next((x for x in sources if plain(want) in plain(x)), None)
    if hit:
        _need(d, "source")
        send("media_player.select_source", source=hit)
        return _say(_after(ae, d, lambda x: plain(str(x.attrs.get("source") or "")) == plain(hit) or plain(hit) in plain(str(x.attrs.get("app_name") or "-"))), f"{d.name} shows {hit}.", d.name)
    app = _APPS.get(want.lower())
    if app and remotes and "android" in f"{remotes[0].id} {remotes[0].model} {remotes[0].attrs.get('activity_list') or ''}".lower() or app and remotes and remotes[0].attrs.get("current_activity") is not None:
        send("remote.turn_on", remotes[0].id, activity=app)
        now = _after(ae, d, lambda x: app in (x.attrs.get("app_id"), x.attrs.get("current_activity")) or any(y.id == remotes[0].id and y.attrs.get("current_activity") == app for y in ae.devices()))
        return (f"{want.title()} is open on {d.name}.", {"status": "done"}) if now else (f"I asked {d.name} to open {want.title()}, but it hasn't confirmed it.", {"status": "unknown"})
    raise ValueError(f"{d.name} has no input or app called \"{want}\" that I can reach" + (f". It offers {listed(sources[:12])}" if sources else ". It lists none; is it switched on?"))
