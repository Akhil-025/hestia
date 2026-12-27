"""
modules/charon/route.py

Decides, without a language model, whether a request is about travel and what it asks.

Each phrase names a trip, a journey, a booking or a travel document. "What's the weather in Goa" stays with Chronos,
"convert 100 dollars" with Pluto and "status of flight AI 542" with Prometheus.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from modules.charon.words import KINDS, MOVES, STAYS

_LEAD = re.compile(r"^\s*(?:hey\s+)?(?:hestia[,\s]+|charon[,:\s]+)?(?:please\s+|can you\s+|could you\s+|would you\s+|i want (?:you )?to\s+|i(?:'d| would) like (?:you )?to\s+|help me (?:to )?)*", re.I)
_MOVE = "|".join(KINDS[k] for k in MOVES)
_STAY = "|".join(KINDS[k] for k in STAYS)
_BOOKABLE = "|".join([_MOVE, _STAY, KINDS["activity"]])
_TRIP = r"(?:trip|journey|vacation|holiday|tour|travel|honeymoon|getaway)"
_T = rf"(?:(?:my |the |our |this )?(?P<trip>[\w .&'-]+?) {_TRIP}|(?:my |the |our |this )?(?:next |current |upcoming )?{_TRIP})"
_T2 = _T.replace("P<trip>", "P<trip2>")
_DOC = r"passports?|visas?|travel insurance|(?:travel |entry |inner line |protected area )?permits?|boarding pass(?:es)?|driving licen[cs]e|international driving permit|vaccination certificates?|aadhaar|travel documents?|tickets?"
_WHO = r"(?:(?P<who>my|our|[A-Za-z]+'s) )?"
_FORMS: tuple[tuple[str, str, "re.Pattern[str]"], ...] = tuple((i, a, re.compile(rf"^(?:{p})\s*[?.!]*\s*$", re.I | re.S)) for i, a, p in (
    # a trip in trouble comes first: "my flight is cancelled"
    ("disruption", "late", rf"(?:my |our |the )?(?P<k>{_MOVE})(?: (?P<n>[A-Z0-9]{{2}} ?\d{{2,4}}|\d{{5}}))? (?:is|was|has been|got|will be) (?:delayed|late|running late)(?:(?: by)? (?:about |around )?(?P<h>\d+(?:\.\d+)?|an?|half an) ?(?P<u>hours?|hrs?|minutes?|mins?))?"),
    ("disruption", "off", rf"(?:my |our |the )?(?P<k>{_BOOKABLE})(?: (?P<n>[A-Z0-9]{{2}} ?\d{{2,4}}|\d{{5}}))?(?: to (?P<to>[\w ]+?))? (?:is|was|has been|got|just got) cancell?ed(?: by .+)?"),
    ("disruption", "missed", rf"(?:i|we)(?:'ve| have)? (?:just )?missed (?:my|our|the) (?:connecting |connection|)(?P<k>{_MOVE}|)(?: (?P<n>[A-Z0-9]{{2}} ?\d{{2,4}}))?(?: to (?P<to>[\w ]+))?|(?:will|would) i miss my connection|(?:am i|are we) going to miss (?:my|our) connection"),
    ("disruption", "watch", rf"(?:check|is|are|watch|track) (?:all )?(?:my |our )(?P<k>{_MOVE})(?: (?:on time|for delays|status))?|any (?:delays|disruptions) (?:on|for|in) (?:my |our )?(?:{_TRIP}|flights?|trains?)"),
    ("disruption", "history", rf"(?:show )?(?:my )?(?:travel |{_TRIP} )(?:disruptions|delays|disruption history)"),
    ("disruption", "emergency", r"(?:travel emergency|emergency (?:travel )?(?:help|arrangements)|i need emergency travel(?: arrangements)?)(?: (?:in|from) (?P<x>[\w ]+?))?(?: to (?P<to>[\w ]+))?|emergency (?:numbers?|contacts?) (?:in|for) (?P<x2>[\w ]+)|(?:i(?:'ve| have)? )?(?:lost|someone stole) my passport(?: in (?P<x3>[\w ]+))?"),
    # trips
    ("trip", "create", rf"(?:plan|create|start|add|make|set up|organi[sz]e) (?:an? |my |our |the )?(?:new )?(?P<what>(?:[\w-]+ ){{0,4}}?{_TRIP}) (?:to|for|in|around|through|called|across) (?P<x>.+)|(?:plan|create) (?:an? )?(?P<what2>(?:business|family|group|solo|weekend|road|domestic|international|leisure) (?:[\w-]+ )?{_TRIP})(?P<x2>)|(?:plan|create|start|add) (?:an? |my )?(?:new )?(?:trip|vacation|holiday)|(?:i'm|i am|we're|we are) (?:travell?ing|flying) to (?P<x3>.+)"),
    ("trip", "stop", rf"add (?P<x>.+?) (?:as a stop )?to {_T}(?: itinerary| route)?(?: (?P<x9>(?:from|on) .+))?"),
    ("trip", "unstop", rf"remove (?P<x>.+?) from {_T}"),
    ("trip", "delete", rf"(?:delete|remove|forget) {_T}"),
    ("trip", "cancel", rf"cancel {_T}"),
    ("trip", "move", rf"(?:move|shift|change|reschedule|postpone) (?:the dates? of )?{_T}(?: dates?)? to (?P<x>.+)"),
    ("trip", "purpose", rf"(?:mark|make|set) {_T} (?:as )?(?:an? )?(?P<x>business|leisure|family|group)(?: trip)?"),
    ("trip", "optimise", rf"(?:optimi[sz]e|find the best) (?:the )?(?:route|order) (?:of|for) {_T}|optimi[sz]e {_T2} route|what(?:'s| is) the best (?:order|route) (?:to visit|for) (?P<x>.+)"),
    ("trips", "list", rf"(?:show|list)(?: me)? (?:all )?(?:my |our )?(?P<x>upcoming|past|planned|completed|cancelled|business|international|domestic)? ?(?:trips|journeys|travel plans|vacations|holidays)|(?:what|which) trips (?:do i have|are coming up|have i planned)|when is my next (?:trip|vacation|holiday)|where am i (?:going|travell?ing) next"),
    # bookings
    ("booking", "add", rf"(?:i(?:'ve| have)?|we(?:'ve| have)?|have) (?:just )?(?:booked|reserved|rented|hired|got) (?P<x>.*?\b(?:{_BOOKABLE})\b.*)|(?:save|add|store|record|log) (?:this |my |a |the )?(?:(?:{_BOOKABLE}|travel) )?(?:booking|reservation|confirmation|ticket)(?: (?:to|for) (?P<trip>[\w ]+?) trip)?\s*:?\s+(?P<x2>.+)|(?:booked) (?P<x3>.*?\b(?:{_BOOKABLE})\b.*)"),
    ("booking", "change", rf"(?:change|modify|move|update|reschedule|rebook) (?:my |our |the )?(?P<k>{_BOOKABLE})(?: (?:booking|reservation))?(?: (?P<n>[A-Z0-9]{{2}} ?\d{{2,4}}|\d{{5}}))?(?: (?:to|in) (?P<to>[A-Z][\w ]+?))? to (?P<x>.+)|(?:change|modify|update) booking (?:number |#)?(?P<id>\d+) to (?P<x2>.+)"),
    ("booking", "cancel", rf"(?:i(?:'ve| have)? )?(?:cancel|cancelled) (?:my |our |the )?(?P<k>{_BOOKABLE})(?: (?:booking|reservation|ticket))?(?: (?P<n>[A-Z0-9]{{2}} ?\d{{2,4}}|\d{{5}}))?(?: (?:to|in|for) (?P<to>[\w ]+?))?|(?:i(?:'ve| have)? )?(?:cancel|cancelled) booking (?:number |#)?(?P<id>\d+)"),
    ("booking", "refund", r"(?:(?:i )?(?:got|received) (?:a |the |my )?refund(?: of)? (?P<x>.+?)|(?:the |my )?refund (?:of (?P<x2>.+?) )?(?:for|from) (?P<y>.+?) (?:came|arrived|was received|is in|has arrived)|expect(?:ing)? (?:a )?refund of (?P<x3>.+?))(?: (?:for|from|on) (?:my |the )?(?P<y2>.+))?"),
    ("booking", "delete", r"(?:delete|remove|forget) booking (?:number |#)?(?P<id>\d+)"),
    ("bookings", "refunds", r"(?:show|list|check)(?: me)? (?:my )?(?:pending |travel )?refunds|(?:where is|where's|any news on|what about) my (?:travel |flight |hotel |train |ticket )?refund|which refunds are (?:pending|outstanding|due)"),
    ("bookings", "checkin", rf"when (?:can|do|should) i check[- ]?in(?: for)?(?: my| the)?(?: (?P<x>{_BOOKABLE}))?(?: .*)?|(?:check me in|how do i check in) (?:for|to) (?:my |the )?(?P<x2>{_BOOKABLE})|(?:when is|what time is) (?:my |the )?(?:(?P<x3>{_BOOKABLE}) )?check[- ]?(?:in|out)(?: time)?"),
    ("bookings", "list", rf"(?:show|list|find|what are|what is|what's)(?: me)? (?:all )?(?:my |our |the )?(?P<x>{_BOOKABLE}|travel|past|cancelled)? ?(?:bookings?|reservations?|booking (?:reference|history)|reservation history|confirmation (?:number|code)|pnr)(?: (?:for|of|in|on) (?:my |the )?(?P<y>.+))?|when (?:is|does) my (?:next )?(?P<x2>{_MOVE})(?: (?:leave|depart|go))?(?: to (?P<y2>[\w ]+))?"),
    # looking for transport and places to stay
    ("search", "compare_add", rf"(?:add|save|note) (?:an? |the )?(?P<k>{_BOOKABLE}) option\s*:?\s+(?P<x>.+)"),
    ("search", "compare", rf"compare (?:my |the |our )?(?:saved )?(?P<k>{_BOOKABLE})(?: options)?(?: (?:for|in|on) (?P<x>.+))?|(?:which|what) (?P<k2>{_STAY}) (?:option )?is (?:cheapest|best)(?: .*)?"),
    ("search", "find", rf"(?:find|search(?: for)?|look for|look up|book|show|get|suggest|i need|we need|reserve|arrange|are there(?: any)?)(?: me| us)? (?:an? |the |some |any |cheap |cheapest |good |direct |last[- ]minute )*(?:(?:economy|premium economy|business class|business|first class|return|round[- ]trip|one[- ]way|night|overnight) )*(?P<k>{_BOOKABLE})(?: tickets?| rides?| rooms?)?(?P<x>(?: .*)?\b(?:from|to|in|near|at|around|for)\b .+)"),
    ("search", "travel", r"how (?:do|can|should) (?:i|we) (?:get|go|travel) (?:from (?P<a>[\w .]+?) )?to (?P<b>[\w .]+?)(?: from (?P<a2>[\w .]+?))?|how (?:long|far) (?:is|does) (?:it (?:take )?|the (?:trip|journey|drive) )?(?:to (?:get|go|travel|drive) )?(?:from (?P<a3>[\w .]+?) )?to (?P<b2>[\w .]+?)(?: from (?P<a4>[\w .]+?))?(?: by (?P<by>\w+))?|(?:travel time|distance) (?:from|between) (?P<a5>[\w .]+?) (?:to|and) (?P<b3>[\w .]+)"),
    # day by day
    ("itinerary", "auto", rf"(?:make|create|plan|suggest|build|generate|fill in)(?: me)? (?:an? |the |my |our )?(?:day[- ](?:by|wise)[- ]?(?:day )?)?(?:itinerary|sightseeing(?: plan)?|days) (?:for|of|in) (?:{_T}|(?P<x>[\w .]+))"),
    ("itinerary", "add", rf"(?:add|put|schedule|plan) (?P<x>.+?) (?:to|in|into|on) (?:the |my |our )?(?:(?P<trip>[\w ]+?) )?(?:trip )?itinerary(?: (?:on|for|at) (?P<y>.+))?|(?:add|schedule|plan) (?P<x2>.+?) on day (?P<day>\d+)(?: at (?P<at>[\d:]+ ?(?:am|pm)?))?(?: of {_T2})?"),
    ("itinerary", "move", r"move (?P<x>.+?) to day (?P<day>\d+)(?: at (?P<at>[\d:]+ ?(?:am|pm)?))?(?: of .*)?"),
    ("itinerary", "remove", r"(?:remove|delete|drop) (?P<x>.+?) from (?:the |my |our )?(?:(?P<trip>[\w ]+?) )?(?:trip )?itinerary"),
    ("itinerary", "export", rf"(?:export|save|download|print|share|send)(?: me)? (?:the |my |our )?(?:(?P<trip>[\w ]+?) )?(?:trip )?itinerary(?: .*)?|(?:make|save) {_T2} (?:available )?offline"),
    ("itinerary", "show", rf"(?:show|what(?:'s| is)|read|give me)(?: me)? (?:the |my |our )?(?:(?P<trip>[\w ]+?) )?(?:trip )?itinerary(?: (?:for|of|on) (?P<y>.+))?|(?:show|open)(?: me)? {_T2}|what(?:'s| is| are we doing| am i doing) (?:the plan )?(?:on|for) day (?P<day>\d+)(?: .*)?"),
    # papers
    ("visa", "need", r"(?:do|will|would) (?:i|we|(?P<who>[A-Za-z]+)) need a visa (?:for|to (?:visit|enter|go to|travel to)) (?P<x>[\w .]+)|(?:what are the )?(?:visa|entry|travel) (?:requirements?|rules) (?:for|to (?:enter|visit)) (?P<x2>[\w .]+)|(?:which|what) countries can i (?:visit|travel to|go to) without a visa(?P<free>)|what do i need to (?:enter|travel to|visit) (?P<x3>[\w .]+)"),
    ("visa", "apply", r"(?:i(?:'ve| have)? )?(?:applied|apply) for (?:a |an |my |the )?(?P<x>[\w ]+?) visa(?: (?:on|today|yesterday) ?(?P<y>.*))?|(?:track|start) (?:a |my )?(?P<x2>[\w ]+?) visa application"),
    ("visa", "update", r"(?:my |the )?(?P<x>[\w ]+?) visa (?:application )?(?:is|was|has been|got) (?P<s>approved|granted|issued|rejected|refused|denied|submitted|in process|under review|biometrics done|collected)(?: .*)?"),
    ("visa", "status", r"(?:show|check|what(?:'s| is))(?: me)? (?:my |the )?(?:status of (?:my )?)?(?:(?P<x>[\w ]+?) )?visa (?:applications?|status)(?: status)?"),
    ("document", "add", rf"(?:my|our|(?P<who>[A-Za-z]+)'s) (?P<k>{_DOC})(?: (?:number )?(?:is )?(?P<num>(?=[A-Z0-9]*\d)[A-Z0-9]{{5,15}}))?,?(?: and)? (?:it )?(?:expires?|is valid (?:until|till)|valid (?:until|till)|expiry(?: date)?(?: is)?)(?: on)? (?P<x>.+)|(?:add|save|store|register) (?:my |(?P<who2>[A-Za-z]+)'s |the |an? )?(?P<k2>{_DOC})(?: (?:for|to) (?:my |the )?(?P<trip>[\w ]+?) trip)?(?:\s*:|,)?\s*(?P<x2>.*)"),
    ("document", "expiring", rf"(?:which|what|are any|do any)(?: of my)? (?:travel )?(?:documents|{_DOC}) (?:expire|are expiring|expiring|about to expire)(?: soon)?|(?:when does|when do|is) (?:my |(?P<who>[A-Za-z]+)'s )(?P<k>{_DOC}) (?:expire|expiring|still valid|valid)(?: .*)?|(?:check|show) (?:my )?(?:travel )?document expiry"),
    ("document", "list", rf"(?:show|list|find|where is|where's)(?: me)? (?:all )?(?:my |our |(?P<who>[A-Za-z]+)'s |the )?(?P<k>travel documents|{_DOC})(?: (?:for|of) (?:my |the )?(?P<x>.+))?"),
    ("document", "remove", rf"(?:delete|remove|forget) (?:my |(?P<who>[A-Za-z]+)'s |the )(?P<k>{_DOC})(?: (?:record|details))?"),
    ("document", "checklist", rf"(?:what documents (?:do i|do we) need|am i ready|are we ready|is everything ready|travel checklist|document checklist)(?: for {_T})?"),
    # money
    ("trip_money", "set", rf"(?:set|make|my|the|our) ?(?:my |the |our |a )?(?:(?P<cat>transport|travel|stay|hotel|accommodation|food|activity|activities|shopping|other) )?budget (?:for|of) {_T} (?:to|is|at|as)? ?(?P<x>.+)|(?:set|my|the) (?:the |my )?{_T2}(?: (?P<cat2>transport|stay|hotel|accommodation|food|activity|activities|shopping|other))? budget (?:to|is|at|as) (?P<x2>.+)"),
    ("trip_money", "estimate", rf"(?:estimate|what(?:'s| is)) (?:the )?(?:cost|budget) (?:of|for) (?:an? )?(?:(?P<days>\d+)[- ]day )?(?:trip|holiday|vacation) to (?P<x>.+)|(?:estimate|how much (?:will|would|does)|what (?:will|would)) (?:the cost of )?{_T}(?: cost)?(?: .*)?"),
    ("trip_money", "spent", rf"(?:(?P<who>i|we|[A-Z][a-z]+) )?(?:spent|paid) (?P<x>.+?) (?:on|for) (?P<y>.+?) (?:on|during|in|for) {_T}(?P<z>,? .*)?|(?:add|log) (?:an? )?{_T2} expense\s*:?\s+(?P<x2>.+)"),
    ("trip_money", "split", rf"(?:who owes (?:what|whom|who)|settle up|split (?:the )?(?:costs?|expenses?|bill))(?: (?:on|for|in|of) {_T})?|(?:show )?{_T2} (?:balances|settlement)"),
    ("trip_money", "show", rf"(?:show|what(?:'s| is)|how(?:'s| is))(?: me)? (?:the |my |our )?(?:budget|spending|costs?|expenses) (?:for|of|on) {_T}|how much (?:have (?:i|we)|did (?:i|we)) (?:spent|spend) on {_T2}|(?:show )?(?:my |the |our )?(?P<trip3>[\w ]+?) trip (?:budget|spending|costs?|expenses)"),
    # about a place
    ("destination", "season", r"(?:when (?:is|should|'s) (?:the )?(?:best (?:time|month|season)|i|we) (?:to )?(?:visit|go to|travel to)|best (?:time|month|season) to (?:visit|go to)) (?P<x>[\w .]+)|where (?:should|can|could) (?:i|we) (?:go|travel) in (?P<month>\w+)"),
    ("destination", "weather", rf"what(?:'s| is| will)? (?:the )?weather (?:be )?(?:like )?(?:during|on|for) {_T}|weather (?:for|during) {_T2}|what(?:'s| is) (?P<x>[\w .]+?) like in (?P<month>january|february|march|april|may|june|july|august|september|october|november|december)|what should i pack for (?:my |the |our )?(?:(?P<trip3>[\w ]+?) )?trip"),
    ("destination", "safety", r"(?:is it|is) (?:safe to (?:travel|go|visit) (?:to )?(?P<x>[\w .]+)|(?P<x2>[\w .]+?) safe (?:to (?:visit|travel to)|for (?:tourists|travell?ers)))|(?:travel )?(?:advisory|advisories|safety advice|travel advice|travel warnings?|travel restrictions) (?:for|in|to) (?P<x3>[\w .]+)"),
    ("destination", "watch", r"(?:watch|monitor|alert me (?:to|about)) (?:travel )?(?:advice|advisories|restrictions|warnings) (?:for|in|to) (?P<x>[\w .]+)|stop (?:watching|monitoring) (?:travel )?(?:advice|advisories|restrictions) (?:for|in) (?P<stop>[\w .]+)"),
    ("destination", "customs", r"(?:what are the )?(?:local )?(?:customs|etiquette|local laws|local regulations|local rules|laws for tourists)(?: and \w+)? in (?P<x>[\w .]+)|what should (?:i|tourists) (?:not do|avoid|know about customs) in (?P<x2>[\w .]+)"),
    ("destination", "transport", r"how (?:do|can) (?:i|we|people) get around (?:in )?(?P<x>[\w .]+)|(?:local|public) transport(?:ation)? (?:in|for) (?P<x2>[\w .]+)"),
    ("destination", "access", r"(?:is|how) (?P<x>[\w .]+?) (?:is )?(?:wheelchair[- ](?:friendly|accessible)|accessible for (?:wheelchairs|disabled .*))|(?:wheelchair accessibility|accessible places) (?:in|of) (?P<x2>[\w .]+)|wheelchair[- ]accessible (?:places|hotels|sights) in (?P<x3>[\w .]+)"),
    ("destination", "about", r"(?:what(?:'s| is) there to (?:see|do) in|(?:top )?(?:things|places) to (?:see|do|visit) in|what (?:should|can) (?:i|we) (?:see|do|visit) in|travel guide (?:for|to)|sightseeing in|attractions in) (?P<x>[\w .]+)|(?:tell me about|research) (?P<x2>[\w .]+?) (?:as a (?:travel )?destination|for (?:a |my |our )?(?:trip|visit|holiday|vacation))"),
    # people
    ("companion", "join", rf"(?:add )?(?P<x>[A-Z][a-z]+(?:(?:, | and |, and )[A-Z][a-z]+)*) (?:to|is coming on|are coming on|is joining|are joining|joins|is coming with me on) {_T}"),
    ("companion", "leave", rf"(?P<x>[A-Z][a-z]+) (?:is not|isn't|is no longer) (?:coming on|joining) {_T}"),
    ("companion", "profile", r"(?P<x>[A-Z][a-z]+)(?:'s)? (?:(?P<k>emergency contact|dietary requirements?|diet|accessibility needs?|relation) (?:is|are|:) (?P<v>.+)|(?P<k2>needs) (?P<v2>an? wheelchair.*|assistance.*|step[- ]free.*))"),
    ("companion", "contacts", rf"(?:show |what are )?(?:the |my |our )?(?:travel )?emergency contacts?(?: (?:for|of) (?:{_T}|(?P<x>[A-Z][a-z]+)))?"),
    ("companion", "list", rf"(?:show|list|who are)(?: me)? (?:my |the |our )?(?:travel companions|co-?travell?ers|travell?er profiles|travell?ers)(?: (?:for|on|of) {_T})?|who(?:'s| is) (?:coming|going|travell?ing)(?: with me)? on {_T2}"),
    # points and habits
    ("loyalty", "add", r"(?:add|save|register) (?:my )?(?P<x>[\w &'-]+?) (?:membership|frequent[- ]flyer|loyalty|rewards?)(?: (?:account|number|programme|program|card|membership))*(?: (?:number )?(?P<num>[A-Z0-9][A-Z0-9 -]{4,18}[A-Z0-9]))?(?:,? (?:tier |status )?(?P<tier>silver|gold|platinum|diamond|blue|classic|titanium)(?: tier| status)?)?(?:,? (?:with )?(?P<pts>[\d,]+) (?:points|miles))?"),
    ("loyalty", "points", r"(?:i (?:have|got|earned|redeemed|used|spent)|(?P<set>set)|add) (?P<n>[\d,]+) (?:(?P<x>[\w &'-]+?) )?(?:reward )?(?:points|miles)(?: (?:in|on|with|to|from|at) (?:my )?(?P<x2>[\w &'-]+?))?(?:,? (?:for|on) (?P<why>.+?))?(?:,? (?:which |that )?expir(?:e|es|ing)(?: on)? (?P<exp>.+))?"),
    ("loyalty", "benefit", r"my (?P<x>[\w &'-]+?) (?:membership|status|tier|card) (?:gives|includes|comes with) (?:me )?(?P<v>.+)|i used (?:my )?(?P<x2>[\w &'-]+?) benefit\s*:?\s+(?P<v2>.+)"),
    ("loyalty", "list", r"(?:show|list|check|what are|how many)(?: me)? (?:all )?(?:my |of my )?(?:travel )?(?:loyalty (?:programmes?|programs?|accounts?|points|memberships?|benefits)|frequent[- ]flyer (?:accounts?|programmes?|miles|numbers?)|(?:reward |travel )points|air miles|miles)(?: do i have)?(?: .*)?|(?:where|how|what) can i (?:use|redeem|do with) my (?:points|miles)(?P<redeem>)(?: .*)?"),
    ("travel_prefs", "set", r"i (?:prefer|like|always want|want) (?:an? |the )?(?P<seat>window|aisle|middle|extra legroom) seats?(?: .*)?|i (?:prefer|like) (?:to fly |flying )(?:with )?(?P<airline>[\w ]+)|i (?:prefer|like) (?:travell?ing |going )?by (?P<mode>train|bus|car|flight|air|road)(?: .*)?|i (?:prefer|like) (?:staying in |to stay in )(?P<stay>(?:hotels?|hostels?|resorts?|homestays?|apartments?|villas?|airbnbs?|guest ?houses?)[\w ]*)|(?:my )?(?:travel )?preferred (?P<k>airlines?|hotels?|hotel chain|cabin|class|seat|accommodation|transport|train class) (?:is|are) (?P<v>.+)|set my travel (?P<k2>diet|meal|seat|cabin|accessibility needs?|dietary requirements?) (?:to|as|preference to) (?P<v2>.+)|i (?:fly|travel) (?P<cabin>economy|premium economy|business|first)(?: class)?|(?:my )?(?:travel|in-?flight|flight) (?P<k3>meal|dietary requirements?|accessibility needs?) (?:is|are) (?P<v3>.+)"),
    ("travel_prefs", "show", r"(?:show|list|what are)(?: me)? (?:my )?travel preferences"),
    ("travel_stats", "all", r"(?:show|give me)(?: me)? (?:my )?travel (?:stat(?:istic)?s|analytics|summary|history|report)|(?:my )?travel (?:stat(?:istic)?s|analytics|history)|how (?:often|many times|much) (?:do|did|have) i travel(?:led)?(?: .*)?|where have i (?:been|travell?ed)(?: .*)?|(?:which|how many) (?:places|countries|cities) have i (?:visited|been to)|how much have i spent on travel(?: .*)?|what(?:'s| is) my average trip cost|how many trips .*"),
))
_NOT_TRAVEL = re.compile(r"\b(?:remind|reminder|calendar|budget app|playlist|movie|song|recipe|code|essay|story|poem|email|invoice|virtual tour|time travel|visa (?:card|debit|credit|bill|payment)|(?:bus|train) (?:stops?|driver|timetable)|(?:meeting|conference|chat|class) ?rooms?|room for (?:the |a |our |my )?(?:meeting|call|class)|bus(?:es)? route in code|canbus|train(?:ing)? (?:a |the |my )?(?:model|data|dataset|plan))\b", re.I)


@dataclass
class Request:
    """What a request asks about travel."""

    intent: str                                             # without the "charon_" prefix
    action: str = ""
    args: dict = field(default_factory=dict)
    said: str = ""


_VAGUE = re.compile(r"^(?:this|that|these|those|my|your|our|his|her|its?|an?|the (?:app|code|file|house|game|meeting|book|movie|case)|case|general|life|work|school|here)\b", re.I)


def _sound(intent: str, action: str, g: dict, body: str) -> bool:
    """Whether a loosely worded phrase is really about travel.

    Args:
        intent (str): The intent it would be.
        action (str): Which kind of travel request it is.
        g (dict): The captured words.
        body (str): The whole request.

    Returns:
        bool: True if so.
    """
    x = next((g[k] for k in ("x", "x2", "x3") if g.get(k)), "") or ""
    if intent == "destination":
        return not (x and _VAGUE.match(x))
    if intent == "trip" and action in ("delete", "cancel") and (g.get("trip") or "the").lower() in ("the", "my", "our", "this"):
        return bool(re.search(r"\b(?:trip|journey|vacation|travel)$", body.rstrip("?.! "), re.I))
    if (intent, action) == ("search", "travel"):
        to = g.get("b") or g.get("b2") or g.get("b3") or ""
        start = any(g.get(k) for k in ("a", "a2", "a3", "a4", "a5", "by"))
        return not _VAGUE.match(to) and (start or bool(re.search(r"\btravel to\b|\b(?:airport|station|city|beach|fort|temple|museum)\b", body, re.I)))
    if (intent, action) == ("companion", "join") and re.match(r"(?:who|what|everyone|nobody|someone|he|she|they|it)\b", x, re.I):
        return False
    if (intent, action) == ("search", "find") and re.search(r"\bapartments?\b", g.get("k") or "", re.I):
        return bool(re.search(r"\d|holiday|vacation|weekend|night", x, re.I))
    return True


def understand(text: str) -> Optional[Request]:
    """Work out what a request asks about travel.

    Args:
        text (str): The request.

    Returns:
        Optional[Request]: The request, or None if it isn't about travel.
    """
    body = _LEAD.sub("", text or "", count=1).strip()
    if not body or len(body) > 6000:
        return None
    for intent, action, rx in _FORMS:
        m = rx.match(body)
        if not m:
            continue
        if (intent, action) != ("booking", "add") and _NOT_TRAVEL.search(body):
            continue
        if not _sound(intent, action, m.groupdict(), body):
            continue
        a = {k: v.strip() for k, v in m.groupdict().items() if v}
        for k in ("x", "y", "k", "a", "b", "v", "who", "trip", "cat"):
            a.setdefault(k, next((a[f"{k}{n}"] for n in range(2, 6) if f"{k}{n}" in a), ""))
        if "free" in m.groupdict() and m.group("free") is not None:
            a["free"] = "yes"
        if "redeem" in m.groupdict() and m.group("redeem") is not None:
            a["redeem"] = "yes"
        return Request(intent, action, a, body)
    return None


def classify(text: str) -> Optional[str]:
    """The Charon intent for a request, for the router.

    Args:
        text (str): The request.

    Returns:
        Optional[str]: Such as ``"charon_trip"``, or None if the request isn't about travel.
    """
    if re.match(r"(?:please )?(?:show|find|open)(?: me)?(?: my| the| some| all(?: my| the)?)? (?:photos?|pictures?|pics|images|videos?|screenshots?)\b", (text or "").strip(), re.I):
        return None                                         # pictures from a trip are Iris's
    r = understand(text)
    return f"charon_{r.intent}" if r else None
