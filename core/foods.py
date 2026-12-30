"""
core/foods.py

What the modules know about ingredients: names (English and Hindi), weights of a cup and a piece, how long they keep, what they
are (meat, dairy, grown underground ...), and their nutrients. Demeter cooks with it, Apollo judges with it.

Nutrients are for 100 g of the raw ingredient, rounded from USDA FoodData Central and IFCT 2017. They are good for comparing
dishes, not for treating an illness.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Optional

#: name | other names | shelf in the shop | g in a cup of 240 ml | g each | kinds | days it keeps | kcal protein carbs fat fibre sodium(mg) sugar
#: kinds: m meat, s fish and seafood, e egg, d dairy, o onion and garlic, r grown underground, g gluten, n nut, h honey, a alcohol, l leafy and rich in vitamin K, p high in potassium
_TABLE = """
rice|chawal, raw rice, white rice, sona masoori, long grain rice|staples|195|0||365|360 7 79 0.6 1.3 2 0.1
basmati rice|basmati|staples|190|0||365|360 8 78 0.6 1.3 2 0.1
brown rice||staples|190|0||180|367 7.5 76 3.2 3.6 5 0.7
flattened rice|poha, beaten rice, aval|staples|100|0||120|350 6.6 77 1.2 2 9 0.5
puffed rice|murmura, kurmura|staples|15|0||60|402 6.3 90 0.5 1.7 3 0.5
wheat flour|atta, whole wheat flour, chapati flour, wholemeal flour|staples|125|0|g|90|340 13 72 2.5 11 2 0.4
plain flour|maida, all purpose flour, all-purpose flour, flour, bread flour|staples|125|0|g|180|364 10 76 1 2.7 2 0.3
semolina|suji, sooji, rava, rawa|staples|170|0|g|120|360 12.7 73 1 3.9 1 0.4
gram flour|besan, chickpea flour|staples|100|0||120|387 22 58 6.7 11 64 11
rice flour|chawal ka atta|staples|150|0||180|366 6 80 1.4 2.4 0 0.1
cornflour|corn starch, cornstarch, corn flour|staples|125|0||365|381 0.3 91 0.1 0.9 9 0
oats|rolled oats, porridge oats|staples|90|0||180|380 13 67 7 10 5 1
ragi flour|ragi, finger millet, nachni|staples|130|0||90|328 7.3 72 1.3 11 11 0.6
vermicelli|seviyan, semiya|staples|110|0|g|180|355 11 74 1 2.5 5 1
pasta|penne, spaghetti, macaroni, fusilli, penne rigate, farfalle, linguine, fettuccine, lasagne sheets|staples|100|0|g|365|371 13 75 1.5 3.2 6 2.7
rice noodles|rice vermicelli, rice sticks|staples|80|0||180|360 6 80 0.6 1.8 180 0.1
quinoa||staples|170|0||365|368 14 64 6 7 5 0
noodles|egg noodles, hakka noodles|staples|80|0|g|180|380 12 74 3 3 40 1.5
bread|bread slices, sandwich bread, white bread, brown bread|bakery|45|30|g|5|260 8.8 49 3.3 2.7 490 5
breadcrumbs||bakery|110|0|g|60|395 13 72 5.3 4.5 730 6
toor dal|arhar dal, tur dal, tuvar dal, pigeon peas, dal, lentils|pulses|200|0||365|343 22 63 1.5 15 17 2
moong dal|yellow moong, mung dal, moong, green gram, mung beans|pulses|200|0||365|347 24 60 1.2 16 15 6
masoor dal|red lentils, masoor|pulses|195|0||365|352 25 63 1 11 6 2
chana dal|split chickpeas, bengal gram|pulses|200|0||365|360 21 60 5.3 12 24 8
urad dal|black gram, split black gram, white urad|pulses|200|0||365|341 25 59 1.6 18 38 2
rajma|kidney beans, red kidney beans, raw kidney beans|pulses|185|0||365|333 24 60 0.8 25 24 2
chickpeas|chole, kabuli chana, chana, garbanzo beans|pulses|200|0||365|364 19 61 6 17 24 11
black chana|kala chana|pulses|200|0||365|360 20 60 5.5 18 25 8
soya chunks|soya, soy chunks, textured soy, meal maker|pulses|50|0||365|345 52 33 0.5 13 20 7
tofu|bean curd|dairy|250|0||7|76 8 1.9 4.8 0.3 7 0.6
potato|aloo, potatoes|vegetables|150|150|rp|21|77 2 17 0.1 2.2 6 0.8
onion|pyaz, onions, red onion, white onion, shallot, shallots|vegetables|115|110|or|30|40 1.1 9.3 0.1 1.7 4 4.2
spring onion|scallion, scallions, spring onions, green onion|vegetables|100|15|ol|7|32 1.8 7.3 0.2 2.6 16 2.3
garlic|lahsun, garlic cloves, garlic clove, garlic paste|vegetables|136|4|or|60|149 6.4 33 0.5 2.1 17 1
ginger|adrak, ginger paste, fresh ginger|vegetables|96|15|r|21|80 1.8 18 0.8 2 13 1.7
ginger garlic paste|ginger-garlic paste, adrak lahsun paste|vegetables|240|0|or|21|90 3 18 0.6 2 300 1.5
tomato|tamatar, tomatoes, cherry tomatoes, plum tomatoes|vegetables|180|100|p|7|18 0.9 3.9 0.2 1.2 5 2.6
chopped tomatoes|tinned tomatoes, canned tomatoes, tomato puree, passata, tomato purée, crushed tomatoes|tins|245|0|p|365|32 1.6 7 0.3 1.9 130 4.4
tomato paste|concentrated tomato|tins|262|0|p|180|82 4.3 19 0.5 4.1 59 12
green chilli|hari mirch, green chillies, chillies, chilli, green chili, red chilli, chili|vegetables|100|4||14|40 2 9 0.2 1.5 7 5
capsicum|bell pepper, shimla mirch, red pepper, green pepper, peppers|vegetables|150|120||10|26 1 6 0.3 2 4 4.2
carrot|gajar, carrots|vegetables|128|60|r|21|41 0.9 10 0.2 2.8 69 4.7
cauliflower|gobi, phool gobi|vegetables|107|600||7|25 1.9 5 0.3 2 30 1.9
cabbage|patta gobi|vegetables|90|900|l|21|25 1.3 6 0.1 2.5 18 3.2
broccoli||vegetables|90|300|l|5|34 2.8 7 0.4 2.6 33 1.7
spinach|palak, baby spinach|vegetables|30|0|lp|3|23 2.9 3.6 0.4 2.2 79 0.4
fenugreek leaves|methi, methi leaves|vegetables|30|0|l|3|49 4.4 6 0.9 5 76 1
peas|matar, green peas, frozen peas|vegetables|145|0||5|81 5.4 14 0.4 5.7 5 5.7
green beans|french beans, beans|vegetables|110|0||6|31 1.8 7 0.2 2.7 6 3.3
okra|bhindi, lady finger, ladies finger|vegetables|100|12||4|33 1.9 7.5 0.2 3.2 7 1.5
aubergine|baingan, brinjal, eggplant, aubergines|vegetables|82|250||7|25 1 6 0.2 3 2 3.5
bottle gourd|lauki, doodhi, dudhi|vegetables|115|600||10|14 0.6 3.4 0 0.5 2 1.5
bitter gourd|karela|vegetables|93|80||7|17 1 3.7 0.2 2.8 5 1
cucumber|kheera|vegetables|120|250||7|15 0.7 3.6 0.1 0.5 2 1.7
beetroot|chukandar, beet|vegetables|136|120|rp|21|43 1.6 10 0.2 2.8 78 7
radish|mooli, daikon|vegetables|116|150|r|10|16 0.7 3.4 0.1 1.6 39 1.9
pumpkin|kaddu|vegetables|116|0|p|60|26 1 6.5 0.1 0.5 1 2.8
sweet potato|shakarkandi|vegetables|133|150|rp|21|86 1.6 20 0.1 3 55 4.2
mushroom|mushrooms, button mushrooms|vegetables|96|18||5|22 3.1 3.3 0.3 1 5 2
sweetcorn|corn, sweet corn, makai|vegetables|145|0||3|86 3.3 19 1.4 2 15 6.3
drumstick|moringa pods, sahjan|vegetables|100|50||7|37 2.1 8.5 0.2 3.2 42 3
coriander leaves|dhania, cilantro, fresh coriander, hara dhania, coriander|vegetables|16|0|l|5|23 2.1 3.7 0.5 2.8 46 0.9
mint leaves|pudina, mint|vegetables|25|0||5|44 3.3 8.4 0.7 6.8 30 0
curry leaves|kadi patta|vegetables|15|0.2||10|108 6 19 1 6.4 10 0
basil|fresh basil, basil leaves|vegetables|24|0.5|l|4|23 3.2 2.7 0.6 1.6 4 0.3
lettuce|salad leaves|vegetables|36|300|l|5|15 1.4 2.9 0.2 1.3 28 0.8
lemon|nimbu, lime, lemons, limes, lemon juice, lime juice|fruit|240|45||21|29 1.1 9 0.3 2.8 2 2.5
banana|kela, bananas|fruit|150|118|p|5|89 1.1 23 0.3 2.6 1 12
apple|seb, apples|fruit|125|180||30|52 0.3 14 0.2 2.4 1 10
mango|aam|fruit|165|200||5|60 0.8 15 0.4 1.6 1 14
orange|santra, oranges|fruit|180|130|p|14|47 0.9 12 0.1 2.4 0 9
grapefruit|chakotra|fruit|230|250||21|42 0.8 11 0.1 1.6 0 7
pineapple|ananas|fruit|165|900||4|50 0.5 13 0.1 1.4 1 10
raisins|kishmish|dry goods|145|0||180|299 3.1 79 0.5 3.7 11 59
dates|khajur|dry goods|150|8|p|180|277 1.8 75 0.2 6.7 1 66
milk|doodh, whole milk|dairy|245|0|d|4|64 3.3 4.8 3.5 0 43 4.8
curd|dahi, yogurt, yoghurt, plain yogurt, greek yogurt|dairy|245|0|d|6|61 3.5 4.7 3.3 0 46 4.7
buttermilk|chaas, chhaas|dairy|245|0|d|4|40 3.3 4.8 0.9 0 105 4.8
paneer|cottage cheese, indian cheese|dairy|150|0|d|5|290 19 4.5 22 0 22 2.6
cheese|cheddar, mozzarella, parmesan, parmigiano-reggiano, grated cheese|dairy|113|20|d|21|390 24 2 32 0 650 0.5
butter|makhan, unsalted butter, salted butter|dairy|227|0|d|60|717 0.9 0.1 81 0 340 0.1
ghee|clarified butter|oils|220|0|d|365|900 0 0 100 0 0 0
cream|malai, fresh cream, heavy cream, double cream|dairy|240|0|d|7|290 2.5 4 30 0 35 3.5
condensed milk|milkmaid|dairy|306|0|d|365|321 8 54 8.7 0 127 54
egg|anda, eggs|dairy|243|50|e|21|147 12.6 0.8 10 0 142 0.4
chicken|murgh, chicken breast, chicken thighs, chicken thigh, boneless chicken, chicken pieces, chicken legs|meat and fish|140|0|m|2|165 25 0 7 0 77 0
minced meat|keema, mince, ground beef, minced beef, ground meat, minced lamb, minced chicken|meat and fish|225|0|m|1|230 18 0 17 0 70 0
mutton|goat, lamb, lamb leg, goat meat|meat and fish|140|0|m|3|200 20 0 13 0 75 0
beef|stewing beef, beef brisket|meat and fish|140|0|m|3|220 21 0 15 0 60 0
pork|bacon, ham, pork belly|meat and fish|140|0|m|3|240 19 0 18 0 400 0
fish|machli, white fish, rohu, pomfret, cod, tilapia, fish fillets, surmai|meat and fish|140|0|s|1|110 20 0 3 0 70 0
salmon|salmon fillet|meat and fish|140|0|s|1|208 20 0 13 0 59 0
tuna|tinned tuna|tins|150|0|s|700|116 26 0 1 0 250 0
prawns|jhinga, shrimp, prawn, king prawns|meat and fish|145|0|s|1|85 20 0.2 0.5 0 120 0
oil|cooking oil, vegetable oil, sunflower oil, groundnut oil, mustard oil, rapeseed oil, canola oil, coconut oil, sesame oil, neutral oil|oils|218|0||365|884 0 0 100 0 0 0
olive oil|extra virgin olive oil|oils|216|0||365|884 0 0 100 0 2 0
coconut|nariyal, grated coconut, fresh coconut, desiccated coconut|dry goods|85|400||7|354 3.3 15 33 9 20 6
coconut milk|nariyal ka doodh|tins|240|0||365|200 2 4 21 0 15 2.5
sugar|cheeni, caster sugar, white sugar, brown sugar, granulated sugar, powdered sugar|baking|200|0||730|387 0 100 0 0 1 100
jaggery|gur, gud|baking|200|0||365|383 0.4 98 0.1 0 30 90
honey|shahad|baking|340|0|h|730|304 0.3 82 0 0.2 4 82
salt|namak, sea salt, kosher salt, table salt, rock salt, sendha namak|spices|290|0||999|0 0 0 0 0 38758 0
turmeric|haldi, turmeric powder|spices|130|0||365|312 9.7 67 3.3 23 27 3
red chilli powder|lal mirch, chilli powder, chili powder, cayenne pepper, red chilli flakes, chilli flakes, kashmiri chilli powder, paprika|spices|120|0||365|300 13 54 14 30 80 8
coriander powder|dhania powder, ground coriander|spices|85|0||365|298 12 55 18 42 35 0
cumin seeds|jeera, cumin, whole cumin, cumin powder, ground cumin, roasted cumin|spices|96|0||365|375 18 44 22 11 168 2
mustard seeds|rai, sarson, black mustard seeds|spices|160|0||365|508 26 28 36 12 13 7
garam masala||spices|100|0||270|379 15 45 15 25 97 3
asafoetida|hing|spices|100|0||365|297 4 68 1 4 28 0
fenugreek seeds|methi dana, methi seeds|spices|180|0||365|323 23 58 6 25 67 0
black pepper|kali mirch, pepper, peppercorns, ground black pepper, black peppercorns|spices|110|0||365|251 10 64 3.3 25 20 0.6
cardamom|elaichi, green cardamom, cardamom pods|spices|95|0.3||365|311 11 68 6.7 28 18 0
cinnamon|dalchini, cinnamon stick, cinnamon powder|spices|125|3||365|247 4 81 1.2 53 10 2
cloves|laung, clove, whole cloves|spices|100|0.1||365|274 6 66 13 34 277 2.4
bay leaf|tej patta, bay leaves|spices|10|0.3||365|313 7.6 75 8.4 26 23 0
dried mango powder|amchur, aamchur|spices|110|0||365|320 2.5 80 1 7 40 55
kasuri methi|dried fenugreek leaves|spices|15|0||365|320 23 50 6 25 70 0
sambar powder||spices|100|0||270|330 13 50 10 25 150 3
chaat masala||spices|120|0||365|200 7 35 5 12 14000 3
carom seeds|ajwain|spices|110|0||365|305 16 43 25 39 10 0
oregano|dried oregano, italian seasoning, mixed herbs, dried herbs, thyme, rosemary|spices|45|0||365|265 9 69 4.3 42 25 4
tamarind|imli, tamarind paste|spices|250|0||365|239 2.8 63 0.6 5 28 39
vinegar|sirka, white vinegar, cider vinegar, balsamic vinegar|sauces|240|0||730|20 0 0.6 0 0 3 0.2
soy sauce|soya sauce, dark soy sauce, light soy sauce|sauces|255|0|g|365|53 8 5 0.6 0.8 5500 0.4
tomato ketchup|ketchup, tomato sauce|sauces|270|0||180|101 1 27 0.1 0.3 900 21
mayonnaise|mayo|sauces|220|0|e|60|680 1 0.6 75 0 635 0.6
fish sauce|oyster sauce|sauces|270|0|s|365|35 5 4 0 0 7850 4
stock|chicken stock, vegetable stock, beef stock, broth, water and stock cube|sauces|240|0||4|6 0.5 0.6 0.2 0 340 0.2
baking powder||baking|220|0||365|53 0 28 0 0.2 10600 0
baking soda|bicarbonate of soda, meetha soda, cooking soda|baking|220|0||730|0 0 0 0 0 27360 0
yeast|dry yeast, instant yeast, active dry yeast, fresh yeast|baking|150|0||365|325 40 41 7.6 27 51 0
cocoa powder|cocoa|baking|85|0||730|228 20 58 14 37 21 1.8
dark chocolate|chocolate, chocolate chips|baking|170|0|d|365|546 5 61 31 7 24 48
vanilla|vanilla extract, vanilla essence|baking|208|0||999|288 0 13 0 0 9 13
peanuts|moongphali, groundnuts, peanut, roasted peanuts|dry goods|146|0||120|567 26 16 49 8.5 18 4.7
peanut butter||dry goods|258|0||120|588 25 20 50 6 430 9
cashews|kaju, cashew nuts, cashew|dry goods|137|1.6|n|180|553 18 30 44 3.3 12 6
almonds|badam, almond, flaked almonds, ground almonds|dry goods|143|1.2|n|180|579 21 22 50 12.5 1 4.4
walnuts|akhrot|dry goods|117|4|n|120|654 15 14 65 6.7 2 2.6
sesame seeds|til, white sesame|dry goods|144|0||180|573 18 23 50 12 11 0.3
poppy seeds|khus khus|dry goods|140|0||180|525 18 28 42 20 26 3
wine|red wine, white wine, cooking wine|sauces|240|0|a|5|83 0.1 2.6 0 0 5 0.6
tea|chai patti, tea leaves, tea powder, black tea|drinks|80|0||365|0 0 0 0 0 0 0
coffee|coffee powder, ground coffee, instant coffee|drinks|80|0||180|0 0 0 0 0 0 0
water|pani, hot water, warm water, cold water, ice, boiling water|tap|240|0||999|0 0 0 0 0 0 0
"""


@dataclass(frozen=True)
class Food:
    """One ingredient."""

    name: str
    also: tuple
    shelf: str
    cup: float
    each: float
    kinds: str
    keeps: int
    per100: tuple                                               # kcal, protein, carbs, fat, fibre (g), sodium (mg), sugar (g)


NUTRIENTS = ("kcal", "protein", "carbs", "fat", "fibre", "sodium", "sugar")
FOODS: dict[str, Food] = {}
_NAMES: dict[str, str] = {}
for _line in _TABLE.strip().splitlines():
    _n, _a, _s, _c, _e, _k, _d, _v = _line.split("|")
    FOODS[_n] = Food(_n, tuple(x.strip() for x in _a.split(",") if x.strip()), _s, float(_c), float(_e), _k, int(_d), tuple(map(float, _v.split())))
    for _x in (_n, *FOODS[_n].also):
        _NAMES.setdefault(_x, _n)
#: Every name of more than two letters as a pattern, the longest first.
_LONGEST = [(w, re.compile(rf"\b{re.escape(w)}(?:s|es)?\b")) for w in sorted(_NAMES, key=len, reverse=True) if len(w) > 2]
#: Words that say how an ingredient is cut or bought, not what it is.
_CUT = re.compile(r"\b(?:finely|roughly|thinly|coarsely|freshly|fresh|chopped|sliced|diced|minced|grated|crushed|ground|peeled|cubed|boiled|cooked|soaked|washed|drained|small|medium|large|big|ripe|raw|dried|whole|halved|slit|deseeded|melted|softened|beaten|optional|to taste|for (?:frying|garnish|serving|greasing)|organic|of|the|some|extra|more|few|leftover)\b", re.I)


@lru_cache(maxsize=4096)
def food(name: str) -> Optional[Food]:
    """The ingredient behind some words.

    Args:
        name (str): Such as "2 finely chopped onions" or "haldi".

    Returns:
        Optional[Food]: It, or None when it isn't known.
    """
    low = " ".join(re.sub(r"[^a-zé \-]", " ", str(name or "").lower()).split())
    for t in dict.fromkeys((low, " ".join(_CUT.sub(" ", low).split()))):
        for w in (t, t[:-1] if t.endswith("s") else t + "s", t[:-2] if t.endswith("es") else t):
            if w in _NAMES:
                return FOODS[_NAMES[w]]
    for w, rx in _LONGEST:
        if m := rx.search(low):
            # "rice" in "rice noodles" and "milk" in "oat milk" are something else.
            if re.match(r" (?:noodles?|vinegar|wine|paper|cakes?|crackers?|milk|essence|syrup|powder)\b", low[m.end():]) and not re.search(r"powder$", w) or w == "milk" and re.search(r"\b(?:soy|soya|oat|almond|cashew|rice)\s$", low[:m.start()]):
                continue
            return FOODS[_NAMES[w]]
    return None


ML = {"tsp": 5.0, "tbsp": 15.0, "cup": 240.0, "ml": 1.0, "l": 1000.0, "fl oz": 29.57, "pint": 473.0, "katori": 150.0, "glass": 250.0}
GRAMS = {"g": 1.0, "kg": 1000.0, "oz": 28.35, "lb": 453.6, "mg": 0.001}
_UNIT = {"teaspoon": "tsp", "teaspoons": "tsp", "tsps": "tsp", "ts": "tsp", "tablespoon": "tbsp", "tablespoons": "tbsp", "tbsps": "tbsp", "tbs": "tbsp", "cups": "cup", "grams": "g", "gram": "g", "gm": "g", "gms": "g", "gr": "g", "kilo": "kg", "kilos": "kg", "kgs": "kg", "kilogram": "kg", "kilograms": "kg",
         "millilitre": "ml", "millilitres": "ml", "milliliters": "ml", "mls": "ml", "litre": "l", "litres": "l", "liter": "l", "liters": "l", "ltr": "l", "ounce": "oz", "ounces": "oz", "pound": "lb", "pounds": "lb", "lbs": "lb", "katoris": "katori", "glasses": "glass", "pints": "pint", "fluid ounce": "fl oz", "fluid ounces": "fl oz"}
_UNITS = "|".join(sorted({*_UNIT, *ML, *GRAMS}, key=len, reverse=True))
_COUNT = {"clove": 1, "cloves": 1, "piece": 1, "pieces": 1, "slice": 1, "slices": 1, "sprig": 0, "sprigs": 0, "bunch": 0, "bunches": 0, "handful": 0, "handfuls": 0, "pinch": 0, "pinches": 0, "dash": 0, "tin": 0, "tins": 0, "can": 0, "cans": 0, "stick": 1, "sticks": 1, "leaf": 1, "leaves": 1, "packet": 0, "packets": 0, "inch": 0, "inches": 0, "knob": 0, "sprinkling": 0, "stalk": 1, "stalks": 1, "head": 1, "heads": 1}
_ABOUT = {"pinch": 0.4, "dash": 0.6, "sprinkling": 2, "handful": 25, "bunch": 80, "sprig": 3, "tin": 400, "can": 400, "packet": 200, "inch": 7, "knob": 15}
_FRAC = {"½": "1/2", "¼": "1/4", "¾": "3/4", "⅓": "1/3", "⅔": "2/3", "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8"}
_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "half": 0.5, "dozen": 12, "quarter": 0.25}
_AMOUNT = r"\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?"


def number(t: str) -> Optional[float]:
    """An amount as recipes write it.

    Args:
        t (str): "1 1/2", "½", "2", "a", "half a", "a dozen".

    Returns:
        Optional[float]: An amount as recipes write it.
    """
    t = t.lower().strip()
    if re.fullmatch(_AMOUNT, t):
        try:
            return float(sum(Fraction(x) for x in t.split()))
        except ZeroDivisionError:                # "1/0"
            return 0.0
    found = [_WORDS[w] for w in t.split() if w in _WORDS]
    return float(min(found) if 0.5 in found or 0.25 in found else max(found)) if found else None


def ingredient(line: str) -> dict:
    """Read one line of a recipe or a shopping list.

    Args:
        line (str): Such as "1 1/2 cups rice, washed".

    Returns:
        dict: ``amount`` (or None), ``unit``, ``name`` as written, ``note``, ``food`` (the known name or "") and ``grams`` (or None).
    """
    return dict(_read(str(line)))


@lru_cache(maxsize=4096)
def _read(line: str) -> dict:
    """Read one line of a recipe or a shopping list.

    Args:
        line (str): Such as "1 1/2 cups rice, washed".

    Returns:
        dict: ``amount`` (or None), ``unit``, ``name`` as written, ``note``, ``food`` (the known name or "") and ``grams`` (or None).
    """
    t = " ".join(str(line).replace("\u2013", "-").replace("⁄", "/").split()).strip(" -•*·")
    for a, b in _FRAC.items():
        t = re.sub(rf"(\d?)\s*{a}", lambda m, b=b: (m[1] + " " if m[1] else "") + b, t)
    back = re.fullmatch(rf"([a-z][a-z -]*?)\s*[:-]?\s*({_AMOUNT})\s*({_UNITS}|{'|'.join(_COUNT)})?", t, re.I)
    if back:                                                    # "milk 2 litres"
        t = f"{back[2]} {back[3] or ''} {back[1]}"
    t = re.sub(r"^(sprinkling|handful|pinch|dash|bunch|knob)\b", r"1 \1", t, flags=re.I)
    note = "; ".join(re.findall(r"\(([^)]*)\)", t))
    inner = re.search(rf"\((?:about |approx\.? )?({_AMOUNT})\s*({_UNITS})\b\)", t, re.I)
    t = re.sub(r"\([^)]*\)", " ", t)
    t, _, tail = t.partition(",")
    note = "; ".join(x for x in (tail.strip(), note) if x)
    m = re.match(rf"\s*(?:about |approx\.? )?(?P<a>{_AMOUNT}|half an?|an?(?: half)?(?: dozen)?|one|two|three|four|five|six|seven|eight|nine|ten|twelve|half|quarter)(?:\s*(?:-|to)\s*(?P<b>{_AMOUNT}))?\s*(?P<d>dozen\s+)?(?:heaped |level |generous |small |medium |large |big )*(?P<u>{_UNITS}|{'|'.join(_COUNT)})?\b\.?\s*(?:of )?(?P<n>.*)", " ".join(t.split()), re.I)
    amount, unit, name = None, "", " ".join(t.split())
    if m and m["n"]:
        amount, unit, name = number(m["a"]), (m["u"] or "").lower(), m["n"].strip()
        if m["b"] and amount is not None:
            amount = (amount + (number(m["b"]) or amount)) / 2
        amount = amount * 12 if m["d"] and amount else amount
        unit = _UNIT.get(unit, unit)
    f = food(name)
    out = {"amount": amount, "unit": unit, "name": name, "note": note, "food": f.name if f else "", "grams": None}
    if inner:
        out["grams"] = grams(float(number(inner[1]) or 0), _UNIT.get(inner[2].lower(), inner[2].lower()), f)
        out["grams"] = out["grams"] * (amount or 1) if out["grams"] and unit in ("tin", "tins", "can", "cans", "packet", "packets", "piece", "pieces", "") else out["grams"]
    if out["grams"] is None and amount is not None:
        out["grams"] = grams(amount, unit, f)
    return out


def grams(amount: float, unit: str, f: Optional[Food]) -> Optional[float]:
    """The weight of an amount.

    Args:
        amount (float): How much.
        unit (str): A unit, a word such as "pinch", or "" for pieces.
        f (Optional[Food]): The ingredient, for its density or the weight of a piece.

    Returns:
        Optional[float]: Grams, or None when it can't be told.
    """
    if unit in GRAMS:
        return amount * GRAMS[unit]
    if unit in ML:
        return amount * ML[unit] / 240 * f.cup if f else None
    one = unit.rstrip("s") if unit not in ("inches", "bunches", "pinches") else unit[:-2]
    if one in _ABOUT:
        return amount * _ABOUT[one]
    if f and f.each:
        return amount * f.each
    return None


def nutrients(rows: list[dict]) -> dict:
    """What some ingredients hold together.

    Args:
        rows (list[dict]): Each with ``food`` and ``grams``.

    Returns:
        dict: The ``NUTRIENTS``, and ``unknown``: names that couldn't be counted.
    """
    out: dict = dict.fromkeys(NUTRIENTS, 0.0)
    unknown = []
    for r in rows:
        f = FOODS.get(r.get("food") or "")
        g = r.get("grams")
        if f is None or g is None:
            if not (f and f.name in ("salt", "water", "black pepper", "coriander leaves", "oil", "curry leaves")):
                unknown.append(r.get("name") or r.get("food") or "?")
            continue
        for k, v in zip(NUTRIENTS, f.per100):
            out[k] += v * float(g) / 100
    return {**out, "unknown": unknown}


def is_name(words: str) -> bool:
    """Whether some words are the name of an ingredient and nothing more.

    Args:
        words (str): Such as "salt" or "chopped onions".

    Returns:
        bool: False for "water did we use this week".
    """
    low = " ".join(_CUT.sub(" ", words.lower()).split())
    return any(w in _NAMES for w in (low, low.rstrip("s"), low + "s", low[:-2] if low.endswith("es") else low))


def counted(name: str, amount: Optional[float]) -> str:
    """A name in the singular or plural that goes with a count.

    Args:
        name (str): Such as "green chilli, slit".
        amount (Optional[float]): How many.

    Returns:
        str: "green chillies, slit" for 2.
    """
    bare, comma, rest = name.partition(",")
    low = bare.lower().strip()
    if amount is None or low not in _NAMES:
        return name
    f = FOODS[_NAMES[low]]
    many = [w for w in (f.name, *f.also) if w.startswith(low[:4]) and w.endswith("s")]
    ones = [w for w in (f.name, *f.also) if w.startswith(low[:4]) and not w.endswith("s")]
    if amount > 1 and not low.endswith("s"):
        got = next((w for w in many if w in (low + "s", low + "es")), low)
    elif amount <= 1 and low.endswith("s"):
        got = next((w for w in ones if low in (w + "s", w + "es")), low)
    else:
        got = low
    return (bare if got == low else got) + comma + rest


def shown(amount: Optional[float], unit: str = "") -> str:
    """An amount as a cook reads it.

    Args:
        amount (Optional[float]): How much.
        unit (str): Its unit. Defaults to ``''``.

    Returns:
        str: "1½ cups", "750 g", "1.2 kg".
    """
    if amount is None:
        return ""
    if unit in ("g", "ml") and amount >= 1000:
        amount, unit = amount / 1000, {"g": "kg", "ml": "l"}[unit]
    if unit in ("g", "ml"):
        step = 1 if amount < 20 else 5 if amount < 200 else 10
        n = f"{max(1, round(amount / step) * step):g}"
    elif unit in ("kg", "l", "oz", "lb"):
        n = f"{amount:.2f}".rstrip("0").rstrip(".")
    else:
        whole, part = divmod(amount, 1)
        near = min((0, 0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1), key=lambda x: abs(x - part)) if amount < 10 else round(part)
        whole, near = (whole + 1, 0) if near == 1 else (whole, near)
        sign = {0: "", 0.25: "¼", 1 / 3: "⅓", 0.5: "½", 2 / 3: "⅔", 0.75: "¾"}[near]
        n = (f"{whole:g}" if whole else "") + sign or ("⅛" if unit in ("tsp", "tbsp", "cup") else "¼")
    many = unit in ("cup", "clove", "slice", "piece", "sprig", "pinch", "tin", "can", "stick", "packet", "handful", "bunch") and amount > 1 and n not in ("1", "¾", "½")
    return n + (f" {unit}{'es' if many and unit[-1] in 'h' else 's' if many else ''}" if unit else "")
