# Hestia every day

One page. Everything here works by voice ("Hestia", then the request), in the web page and on your phone. None of the phrases in the tables needs
the language model, so they answer quickly.

## Once

1. `python main.py --check-config`, then start Ollama and Hestia.
2. Say "scan my laptop", so that "find my resume" works.
3. Connect Google (docs/OPERATIONS.md), or mail and calendar stay empty.
4. Connect your phone: Devices in the web page, "Add a device".
5. Tell her a few things: "my name is Akhil", "remember that my exam is on 20 May", "set a food budget of 8000".

## Morning

| Say | You get |
|---|---|
| good morning | your day, weather, to-do list, bills |
| what's the news today | the headlines |
| I slept 7 hours | kept, with your average |

## During the day

| Say | You get |
|---|---|
| add submit report to my to do list / what are my tasks / mark 1 as done | a list that stays on your laptop |
| remind me to call mom at 6pm / set a timer for 10 minutes | a reminder |
| I spent 250 on lunch / how much did I spend this month | your spending |
| take a note: the bearing arrives on Friday | a note |
| close calculator / volume up / pause the music / take a screenshot | the laptop's controls |
| open my downloads folder / create a word file called family on the desktop | files and folders |
| what is 15 percent of 2400 / convert 5 kg to pounds | a calculated result |
| tcs share price / how is the market | the price now, not a forecast |
| play Kesariya on YouTube | it starts in your browser |

## Evening

| Say | You get |
|---|---|
| give me my evening review | what you did, what is open, tomorrow |
| wake me up at 6:30 | half past six in the morning |
| lock the laptop | locked, while Hestia goes on working |

## When she gets it wrong

- "undo that" takes the last change back.
- "that was wrong" tells her that the wrong part answered.
- "when you hear ..., I mean ..." teaches her a word.
- After an answer she listens for a few seconds more, but only to what sounds like a request. Say "Hestia" first when she doesn't react.
