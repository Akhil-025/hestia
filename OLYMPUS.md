# Hestia · The Pantheon

Launch Hestia as described in README.md. The home page needs no new server dependencies or frontend build step. Extract into a fresh folder and keep your existing private configuration and personal data separate.

## Home

- Write to Hestia and press Enter or Send to continue in the streaming chat. Talk opens the existing voice interface, which needs browser permission and a configured speech backend.
- My day opens the briefing. Past conversations opens History, and Coming up shows your next items. Use Home in the workspace toolbar to return. The /#chat shortcut still works.
- Scroll to The Pantheon to browse all 22 modules. They stand in four groups; search finds them by name or task. Each opens a description, two editable requests and a shortcut to the relevant tool. Choosing a request fills the draft. Review it before sending.
- Hecate still handles routing and permissions. An entry describes a module without forcing a particular handler or checking whether its services are connected.
- Council opens the team page. The menu lists all 30 destinations. Use Ctrl+K, Command+K or Search for tools and modules. Escape closes the dialog.

## Artwork and motion

The figures are flat prints in static/img/prints, and the pages take their colours from them (defined once, in static/fonts.css). The marks of the gods are in static/marks.js. The home page has no moving effects.

Artwork and fonts load locally. The Eczar, Mukta and DM Mono licenses are in static/fonts. Use a modern browser with WebP, dialog and CSS :has() support. Reload the running app if an installed shortcut still shows the previous design.

Light and dark apply to every page. Specialist views such as the TV and party screens retain their layouts. The Android app and device integrations are unchanged.

The separate HTML preview works offline. It demonstrates browsing, drafting and appearance settings. Run the application to send requests or open connected tools.
