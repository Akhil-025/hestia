# Mail and calendar

Say **"is my email connected"** at any time. Hermes tries every connection and says what is wrong.

## Connect your mail (pick one)

| | App password | Google sign-in |
|---|---|---|
| How | `python scripts/connect_mail.py` | say "connect google" |
| Works with | Gmail, Yahoo, iCloud, Zoho, Fastmail, many colleges and companies | Gmail and Google Calendar |
| Lasts | until you change your main password | **7 days**, as long as your Google project is in "Testing" |
| Needs | 2-Step Verification on the account | the file `config/google_credentials.json` |

**For Gmail the app password is the better way**, because it doesn't end every week:

1. Switch on 2-Step Verification: <https://myaccount.google.com/security>
2. Make an app password: <https://myaccount.google.com/apppasswords>. Google shows 16 letters.
3. In Hestia's folder run `python scripts/connect_mail.py`, type your address and paste the letters. Nothing shows while you paste.
4. Restart Hestia and say "check my email".

The password goes into the encrypted vault on this laptop. Never type it into the chat. You can take it back on Google's page at any time.
A college or work account may have app passwords switched off. Outlook.com, Hotmail and Proton let no program in with a password; let them forward
to a Gmail address instead.

## Calendar

Your own calendar on this laptop works at once, without any account. To see another one as well:

- `python scripts/connect_mail.py --calendar` and paste its private link (Google Calendar > Settings > your calendar > "Secret address in iCal format"). Read only, and it never ends.
- or "connect google", which also writes into Google Calendar. What you enter while the sign-in has ended is kept here and given to Google after the next one.

## What you can say

| Mail | Calendar |
|---|---|
| "check my email", then "open 2" | "what's on my calendar tomorrow" |
| "read the latest email from Raj", "summarise it" | "plan a meeting on 2 Feb" (she asks for the time) |
| "reply saying I will be there" | "am I free tomorrow at 4" |
| "send an email to Priya saying the drawings are ready" | "when is my thesis review" |
| "which mails need an answer" | "move my dentist appointment to Friday at 5 pm" |
| "find emails from Raj about the stack" | "cancel my meeting with Raj tomorrow" |
| "what's the verification code" | "clear my calendar tomorrow" |
| "save the attachments", "forward it to Priya" | "add this to my calendar" (with a mail open) |
| "archive it", "delete it", "mark all my mails as read" | "add gym to my calendar every Monday at 6 am" |
| "which newsletters do I get", "unsubscribe from Flipkart" | |
| "tell me when Raj emails me", "tell me about important mail" | |
| "Anil's email is anil@example.com" | |

### By the clock

| You say | Then |
|---|---|
| (nothing) | she speaks up 10 minutes before each appointment that has a time |
| "remind me 15 minutes before every meeting", "remind me 1 hour before my viva", "don't remind me before meetings" | changes that |
| "email Raj tomorrow at 9 am saying ...", or "send it tomorrow at 9" after she has read a mail to you | it goes out then |
| "which mails are waiting to go out", "cancel the mail to Raj" | shows or stops them |
| "remind me of this mail tomorrow at 9" | brings it back |
| "always archive mail from Flipkart", "what are my mail rules", "stop archiving mail from Flipkart" | a standing rule for new mail |

### Buried in your mail

| You say | You get |
|---|---|
| "which bills came by mail" | who, how much, until when |
| "where are my parcels" | the latest state of each order |
| "any tickets in my mail" | bookings with day and number |
| "find the pdf Raj sent me", "show my conversation with Raj" | files; both sides in order |
| "give me my mail briefing" | all of it at a glance |
| "make this a task" (with a mail open) | what it asks for goes onto your to-do list |

### Files and groups

- "email report.pdf to Priya saying here is the draft". She shows the full path before it goes. Files with keys or passwords are never sent.
- "my project group is Raj, Priya and Anil", then "email my project group saying please submit by Friday". Everybody sees the other addresses.

She asks before she sends, forwards, bins, unsubscribes, moves or cancels anything. The bin can be undone in your mail program.

## Limits

- "Important" and "looks like fraud" are judged by rules. They can be wrong in both directions.
- Programs and files with macros are not saved from mails.
- Reminders, rules, and mail for later only work while Hestia is running. A mail that misses its time by more than two hours waits for your "send it now".
- She looks for new mail every three minutes.
- Bills, parcels and tickets are read out of the mails by rules. Check the amount and the date in the mail before you pay. What you paid elsewhere she can't see.
- Invitations to other people need the Google sign-in.
- With the Google sign-in, filing mail needs one more permission; "connect google" asks for it.
