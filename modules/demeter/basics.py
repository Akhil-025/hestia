"""
modules/demeter/basics.py

Recipes that are always there, without the internet: everyday Indian cooking and a few others. Written for Hestia.

Each begins with "# name | serves | minutes | tags"; then ingredients, a blank line, and steps.
"""
from __future__ import annotations

BASICS = """
# Dal tadka | 4 | 35 | indian main lunch dinner protein
200 g toor dal
3 cups water
0.5 tsp turmeric
1 tsp salt
2 tbsp ghee
1 tsp cumin seeds
1 pinch asafoetida
4 cloves garlic, sliced
1 onion, chopped
2 tomatoes, chopped
2 green chillies, slit
0.5 tsp red chilli powder
2 tbsp coriander leaves, chopped

Wash the dal until the water runs clear. Put it in the pressure cooker with the water, turmeric and salt.
Pressure cook on medium heat for 12 minutes, about 4 whistles. Let the pressure fall by itself.
Heat the ghee in a small pan. Add the cumin seeds; when they crackle, add the asafoetida and garlic and fry until the garlic is golden.
Add the onion and green chillies and fry for 6 minutes until light brown.
Add the tomatoes and chilli powder and cook for 5 minutes until soft.
Open the cooker, whisk the dal, stir in the fried mixture and simmer for 5 minutes. Thin it with hot water if you like.
Finish with the coriander leaves.

# Jeera rice | 4 | 25 | indian side lunch dinner
300 g basmati rice
2 tbsp ghee
2 tsp cumin seeds
1 bay leaf
570 ml water
1 tsp salt

Wash the rice three times and soak it for 15 minutes. Drain it well.
Heat the ghee in a heavy pot, add the bay leaf and cumin seeds and let them crackle.
Add the rice and stir gently for 1 minute, so that every grain is coated.
Add the water and salt and bring it to a boil. Cover and cook on the lowest heat for 12 minutes.
Turn the heat off and leave it covered for 5 minutes. Loosen it with a fork.

# Vegetable khichdi | 4 | 30 | indian main lunch dinner light onepot
150 g rice
150 g moong dal
1 tbsp ghee
1 tsp cumin seeds
1 pinch asafoetida
1 inch ginger, grated
1 carrot, diced
100 g peas
1 potato, diced
0.5 tsp turmeric
1.25 tsp salt
1.2 l water

Wash the rice and dal together.
Heat the ghee in the pressure cooker. Add the cumin seeds, then the asafoetida and ginger, and fry for 30 seconds.
Add the vegetables, turmeric and salt and stir for 2 minutes.
Add the rice, dal and water. Pressure cook on medium heat for 12 minutes, about 4 whistles.
Let the pressure fall by itself, stir well, and thin it with hot water. Serve with curd.

# Kanda poha | 2 | 20 | indian breakfast snack quick
150 g flattened rice
1 onion, chopped
1 potato, in small cubes
2 tbsp oil
1 tsp mustard seeds
8 curry leaves
2 green chillies, chopped
30 g peanuts
0.5 tsp turmeric
0.75 tsp salt
1 tsp sugar
1 lemon
2 tbsp coriander leaves, chopped

Rinse the flattened rice in a sieve for a few seconds and let it drain; it should be soft but not wet.
Heat the oil and fry the peanuts for 2 minutes. Take them out.
Add the mustard seeds; when they pop, add the curry leaves, chillies and potato. Cover and cook for 6 minutes until the potato is soft.
Add the onion and turmeric and fry for 3 minutes.
Add the flattened rice, salt, sugar and peanuts. Mix gently, cover and steam on low heat for 2 minutes.
Squeeze the lemon over it and add the coriander leaves.

# Upma | 2 | 20 | indian breakfast quick
150 g semolina
2 tbsp oil
1 tsp mustard seeds
1 tsp chana dal
8 curry leaves
1 onion, chopped
1 inch ginger, chopped
2 green chillies, chopped
1 carrot, in small cubes
450 ml water
1 tsp salt
1 lemon

Roast the semolina in a dry pan on low heat for 4 minutes until it smells nutty. Tip it onto a plate.
Heat the oil. Add the mustard seeds and chana dal; when the dal is golden, add the curry leaves, ginger and chillies.
Add the onion and carrot and fry for 4 minutes.
Add the water and salt and bring it to a boil.
Turn the heat low. Pour in the semolina with one hand while stirring with the other, so that no lumps form.
Cover and cook for 3 minutes. Squeeze the lemon over it.

# Rajma masala | 4 | 60 | indian main lunch dinner protein vegan
250 g rajma, soaked overnight
2 tbsp oil
1 tsp cumin seeds
2 onions, finely chopped
1 tbsp ginger garlic paste
3 tomatoes, pureed
0.5 tsp turmeric
1 tsp red chilli powder
2 tsp coriander powder
1 tsp garam masala
1.5 tsp salt
1 tsp kasuri methi

Soak the rajma for at least 8 hours. Throw the soaking water away.
Cover the beans with 900 ml of fresh water and boil them hard for 10 minutes. This destroys a natural poison in the beans; never skip it.
Close the cooker and pressure cook for 20 minutes, about 7 whistles, until a bean crushes easily. Let the pressure fall by itself.
Heat the oil in a pan, add the cumin seeds, then the onions, and fry for 8 minutes until brown.
Add the ginger garlic paste and fry for 1 minute.
Add the tomatoes and the ground spices and cook for 8 minutes until the oil separates.
Add the beans with their water and the salt. Simmer for 15 minutes, crushing a few beans to thicken it.
Finish with the kasuri methi, rubbed between your palms.

# Chole | 4 | 55 | indian main lunch dinner protein vegan
250 g chickpeas, soaked overnight
2 tbsp oil
1 tsp cumin seeds
2 onions, finely chopped
1 tbsp ginger garlic paste
3 tomatoes, pureed
0.5 tsp turmeric
1 tsp red chilli powder
1 tbsp coriander powder
1 tsp dried mango powder
1 tsp garam masala
1.5 tsp salt
2 tbsp coriander leaves, chopped

Soak the chickpeas for at least 8 hours and drain them.
Pressure cook them with 900 ml of water and half the salt for 20 minutes, about 6 whistles. Let the pressure fall by itself.
Heat the oil, add the cumin seeds, then the onions, and fry for 8 minutes until brown.
Add the ginger garlic paste and fry for 1 minute.
Add the tomatoes and all ground spices and cook for 8 minutes until the oil separates.
Add the chickpeas with their water and the rest of the salt and simmer for 12 minutes.
Finish with the coriander leaves.

# Paneer bhurji | 2 | 20 | indian main breakfast dinner quick protein
250 g paneer, crumbled
2 tbsp oil
1 tsp cumin seeds
1 onion, chopped
1 inch ginger, grated
2 green chillies, chopped
1 capsicum, chopped
2 tomatoes, chopped
0.25 tsp turmeric
0.5 tsp red chilli powder
0.75 tsp salt
0.5 tsp garam masala
2 tbsp coriander leaves, chopped

Heat the oil and add the cumin seeds. When they crackle, add the onion and fry for 5 minutes.
Add the ginger, chillies and capsicum and fry for 2 minutes.
Add the tomatoes, turmeric, chilli powder and salt and cook for 4 minutes until soft.
Add the paneer and garam masala. Mix and cook for 3 minutes, no longer, or it turns rubbery.
Finish with the coriander leaves.

# Palak paneer | 4 | 35 | indian main lunch dinner protein
500 g spinach
250 g paneer, cubed
2 tbsp oil
1 tsp cumin seeds
1 onion, chopped
1 tbsp ginger garlic paste
2 green chillies
1 tomato, chopped
1 tsp coriander powder
0.5 tsp garam masala
1 tsp salt
2 tbsp cream

Boil the spinach for 2 minutes, then put it into ice water. Blend it with the chillies to a smooth paste.
Heat the oil, add the cumin seeds, then the onion, and fry for 6 minutes until golden.
Add the ginger garlic paste and fry for 1 minute. Add the tomato and coriander powder and cook for 4 minutes.
Add the spinach paste, salt and a little water and simmer for 5 minutes.
Add the paneer and garam masala and warm it for 3 minutes. Stir in the cream.

# Aloo gobi | 4 | 35 | indian main side lunch dinner vegan
1 cauliflower, in florets
2 potatoes, cubed
3 tbsp oil
1 tsp cumin seeds
1 inch ginger, grated
2 green chillies, chopped
2 tomatoes, chopped
0.5 tsp turmeric
1 tsp red chilli powder
2 tsp coriander powder
1.25 tsp salt
0.5 tsp garam masala
2 tbsp coriander leaves, chopped

Heat the oil in a wide pan and fry the potatoes for 5 minutes until they colour.
Add the cauliflower and fry for 4 minutes. Take both out.
In the same oil, crackle the cumin seeds, then add the ginger and chillies.
Add the tomatoes, turmeric, chilli powder, coriander powder and salt and cook for 4 minutes.
Put the vegetables back, mix, cover and cook on low heat for 12 minutes. Sprinkle a little water if it sticks.
Finish with the garam masala and coriander leaves.

# Bhindi masala | 3 | 30 | indian side main lunch dinner vegan
400 g okra
3 tbsp oil
1 tsp cumin seeds
2 onions, sliced
0.5 tsp turmeric
1 tsp red chilli powder
2 tsp coriander powder
1 tsp dried mango powder
1 tsp salt

Wash the okra and dry every piece well; water makes it slimy. Cut it into 2 cm pieces.
Heat 2 tablespoons of the oil and fry the okra for 10 minutes without a lid, stirring now and then. Take it out.
Heat the rest of the oil, add the cumin seeds, then the onions, and fry for 6 minutes.
Add the turmeric, chilli powder, coriander powder and salt, then the okra. Cook for 4 minutes.
Finish with the dried mango powder.

# Sambar | 4 | 45 | indian main lunch dinner vegan protein
150 g toor dal
1.2 l water
0.5 tsp turmeric
1 carrot, sliced
2 drumsticks, in pieces
1 onion, in large pieces
1 tomato, chopped
20 g tamarind
2 tbsp sambar powder
1.5 tsp salt
1 tbsp oil
1 tsp mustard seeds
10 curry leaves
1 pinch asafoetida

Pressure cook the dal with half the water and the turmeric for 12 minutes, about 4 whistles. Whisk it smooth.
Soak the tamarind in a cup of hot water for 10 minutes and squeeze out the juice.
Boil the vegetables in the rest of the water with the salt for 10 minutes until nearly soft.
Add the tamarind juice and sambar powder and boil for 6 minutes, until the raw smell is gone.
Add the dal and simmer for 5 minutes.
Heat the oil, pop the mustard seeds, add the curry leaves and asafoetida and pour it over the sambar.

# Curd rice | 2 | 15 | indian main lunch light quick
150 g rice
300 g curd
100 ml milk
0.75 tsp salt
1 tbsp oil
1 tsp mustard seeds
1 tsp urad dal
8 curry leaves
1 green chilli, chopped
1 inch ginger, chopped

Cook the rice very soft with 500 ml of water: 12 minutes in the pressure cooker, or use leftover rice from today.
Mash the rice while it is warm and mix in the milk. Let it cool.
Stir in the curd and salt.
Heat the oil, pop the mustard seeds, fry the urad dal golden, add the curry leaves, chilli and ginger and pour it over the rice.

# Lemon rice | 3 | 15 | indian main lunch vegan quick
200 g rice, cooked and cooled
2 tbsp oil
1 tsp mustard seeds
1 tbsp chana dal
40 g peanuts
10 curry leaves
2 green chillies, slit
0.5 tsp turmeric
1 tsp salt
2 lemons

Heat the oil. Fry the peanuts and chana dal for 2 minutes until golden, then add the mustard seeds and let them pop.
Add the curry leaves, chillies and turmeric and fry for 20 seconds.
Turn off the heat, add the lemon juice and salt.
Add the rice and mix gently until it is yellow all over.

# Vegetable pulao | 4 | 35 | indian main lunch dinner onepot vegan
300 g basmati rice
2 tbsp oil
1 bay leaf
1 cinnamon stick
4 whole cloves
4 cardamom pods
1 onion, sliced
1 tbsp ginger garlic paste
1 carrot, diced
100 g green beans, chopped
100 g peas
1.25 tsp salt
570 ml water

Wash the rice and soak it for 15 minutes. Drain it.
Heat the oil with the whole spices until they smell. Add the onion and fry for 7 minutes until brown.
Add the ginger garlic paste and fry for 1 minute. Add the vegetables and salt and fry for 3 minutes.
Add the rice and stir gently for 1 minute. Add the water and bring it to a boil.
Cover and cook on the lowest heat for 12 minutes. Turn it off and leave it covered for 5 minutes.

# Egg curry | 3 | 35 | indian main lunch dinner protein
6 eggs
2 tbsp oil
1 tsp cumin seeds
2 onions, finely chopped
1 tbsp ginger garlic paste
2 tomatoes, pureed
0.5 tsp turmeric
1 tsp red chilli powder
2 tsp coriander powder
1 tsp salt
0.5 tsp garam masala
300 ml water
2 tbsp coriander leaves, chopped

Boil the eggs for 10 minutes, cool them in cold water and peel them.
Heat the oil, add the cumin seeds, then the onions, and fry for 8 minutes until brown.
Add the ginger garlic paste and fry for 1 minute.
Add the tomatoes, turmeric, chilli powder, coriander powder and salt and cook for 6 minutes until the oil separates.
Add the water and simmer for 5 minutes. Cut slits into the eggs, add them and simmer for 5 minutes more.
Finish with the garam masala and coriander leaves.

# Masala omelette | 1 | 8 | indian breakfast quick protein
3 eggs
1 onion, small, finely chopped
1 green chilli, chopped
1 tbsp coriander leaves, chopped
0.25 tsp salt
0.25 tsp black pepper
1 tbsp oil

Beat the eggs with the onion, chilli, coriander leaves, salt and pepper.
Heat the oil in a pan on medium heat and pour the eggs in.
Cook for 2 minutes until the edge is set, fold or turn it, and cook for 1 minute more, until nothing in it is runny.

# Chicken curry | 4 | 50 | indian main lunch dinner protein
750 g chicken, in pieces
3 tbsp oil
1 bay leaf
1 cinnamon stick
4 whole cloves
3 onions, finely chopped
2 tbsp ginger garlic paste
3 tomatoes, pureed
100 g curd
0.5 tsp turmeric
1.5 tsp red chilli powder
1 tbsp coriander powder
1 tsp garam masala
1.5 tsp salt
2 tbsp coriander leaves, chopped

Don't wash the chicken; that spreads germs around the sink. Pat it dry and wash your hands and the board afterwards.
Heat the oil with the bay leaf, cinnamon and cloves. Add the onions and fry for 10 minutes until brown.
Add the ginger garlic paste and fry for 2 minutes.
Add the tomatoes, turmeric, chilli powder, coriander powder and salt and cook for 7 minutes until the oil separates.
Turn the heat low and stir in the curd, a spoonful at a time.
Add the chicken and fry for 5 minutes. Add 250 ml of water, cover and simmer for 25 minutes. The thickest piece must reach 74 °C inside.
Finish with the garam masala and coriander leaves.

# Lemon garlic fish | 2 | 20 | dinner quick protein light
300 g fish fillets
1 tbsp oil
2 cloves garlic, crushed
1 lemon
0.5 tsp black pepper
0.5 tsp salt
1 tbsp coriander leaves, chopped

Pat the fish dry. Rub it with the garlic, pepper, salt and half the lemon's juice and leave it for 5 minutes.
Heat the oil in a pan on medium heat. Fry the fish for 4 minutes without moving it.
Turn it and fry for 3 minutes more. It is done when it flakes, at 63 °C inside.
Finish with the rest of the lemon and the coriander leaves.

# Roti | 4 | 30 | indian bread side vegan
300 g wheat flour
190 ml water
0.5 tsp salt
2 tsp ghee

Mix the flour and salt, add the water little by little and knead for 8 minutes until the dough is smooth and soft.
Cover it and let it rest for 20 minutes.
Divide it into 12 balls and roll each into a thin round, dusting with flour.
Heat a dry pan until hot. Cook a roti for 30 seconds, turn it, cook for 40 seconds, turn again and press it with a cloth until it puffs.
Brush with a little ghee, or leave it plain.

# Besan chilla | 2 | 20 | indian breakfast quick protein vegan
150 g gram flour
220 ml water
1 onion, finely chopped
1 tomato, finely chopped
1 green chilli, chopped
2 tbsp coriander leaves, chopped
0.25 tsp turmeric
0.25 tsp carom seeds
0.75 tsp salt
2 tbsp oil

Whisk the gram flour, water, turmeric, carom seeds and salt to a smooth batter. Let it rest for 5 minutes.
Stir in the onion, tomato, chilli and coriander leaves.
Heat a little oil in a pan on medium heat, pour in a ladle of batter and spread it thin.
Cook for 3 minutes, turn it and cook for 2 minutes. Repeat with the rest.

# Moong dal chilla | 2 | 25 | indian breakfast protein vegan
200 g moong dal, soaked 3 hours
1 inch ginger
2 green chillies
0.75 tsp salt
0.5 tsp cumin seeds
1 onion, finely chopped
2 tbsp oil

Soak the dal for 3 hours and drain it. Blend it with the ginger, chillies, salt and as little water as possible to a thick batter.
Stir in the cumin seeds and onion.
Heat a little oil in a pan, spread a ladle of batter thin and cook for 3 minutes.
Turn it and cook for 2 minutes. Repeat with the rest.

# Soya chunk curry | 3 | 35 | indian main lunch dinner protein vegan
120 g soya chunks
2 tbsp oil
1 tsp cumin seeds
2 onions, chopped
1 tbsp ginger garlic paste
2 tomatoes, pureed
0.5 tsp turmeric
1 tsp red chilli powder
2 tsp coriander powder
1 tsp salt
0.5 tsp garam masala
350 ml water

Boil the soya chunks in plenty of water for 6 minutes. Drain them, let them cool and squeeze the water out twice.
Heat the oil, add the cumin seeds, then the onions, and fry for 8 minutes until brown.
Add the ginger garlic paste and fry for 1 minute. Add the tomatoes, spices and salt and cook for 6 minutes.
Add the soya chunks and water, cover and simmer for 12 minutes.
Finish with the garam masala.

# Cucumber raita | 4 | 5 | indian side quick
400 g curd
1 cucumber, grated
0.5 tsp cumin powder
0.5 tsp salt
1 tbsp mint leaves, chopped

Squeeze the water out of the cucumber.
Whisk the curd with the salt and cumin powder and stir in the cucumber and mint leaves.

# Tomato pasta | 2 | 25 | italian main lunch dinner quick vegan
200 g pasta
2 tbsp olive oil
3 cloves garlic, sliced
1 tin chopped tomatoes
0.5 tsp red chilli flakes
0.5 tsp oregano
0.75 tsp salt
10 basil leaves

Boil plenty of water with a tablespoon of salt.
Heat the oil in a pan on low heat and cook the garlic for 2 minutes until pale gold. Add the chilli flakes.
Add the tomatoes, oregano and salt and simmer for 12 minutes.
Meanwhile cook the pasta for 9 minutes, or as the packet says. Keep a cup of its water.
Mix the pasta into the sauce with a little of the water and cook for 1 minute. Add the basil.

# Vegetable soup | 3 | 30 | main dinner light vegan
1 tbsp oil
1 onion, chopped
2 cloves garlic, chopped
2 carrots, diced
1 potato, diced
150 g cabbage, shredded
100 g peas
1 l water
1 tsp salt
0.5 tsp black pepper

Heat the oil and soften the onion for 5 minutes. Add the garlic and stir for 1 minute.
Add the carrots, potato, water, salt and pepper and bring it to a boil. Simmer for 12 minutes.
Add the cabbage and peas and simmer for 6 minutes.
Leave it as it is, or blend half of it to make it thicker.

# Banana oats | 1 | 8 | breakfast quick light
50 g oats
250 ml milk
1 banana, sliced
0.25 tsp cinnamon powder
1 tbsp almonds, chopped

Bring the oats and milk to a gentle boil and simmer for 5 minutes, stirring.
Stir in the cinnamon and half the banana.
Top with the rest of the banana and the almonds.

# Vegetable fried rice | 2 | 20 | chinese main dinner quick vegan
150 g rice, cooked and cooled
2 tbsp oil
3 cloves garlic, chopped
1 carrot, in small cubes
80 g green beans, chopped
1 capsicum, chopped
2 spring onions, sliced
1 tbsp soy sauce
1 tsp vinegar
0.5 tsp black pepper
0.25 tsp salt

Heat the oil in a wide pan until very hot. Fry the garlic for 15 seconds.
Add the carrot and beans and fry for 3 minutes, then the capsicum for 1 minute. They should stay crisp.
Add the cold rice, breaking up lumps, and fry for 3 minutes.
Add the soy sauce, vinegar, pepper and salt and toss for 1 minute. Finish with the spring onions.

# Masala chai | 2 | 8 | indian drink quick
300 ml water
200 ml milk
2 tsp tea
1 inch ginger, crushed
2 cardamom pods, crushed
2 tsp sugar

Boil the water with the ginger and cardamom for 3 minutes.
Add the tea and boil for 1 minute.
Add the milk and sugar, let it rise once and simmer for 2 minutes. Strain it into cups.
"""
