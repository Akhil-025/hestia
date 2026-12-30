"""
modules/tethys/hands

Hestia's hands: she does a job on this computer the way you would. She reads the window in front, moves the mouse, presses buttons and types, and asks her other modules for what she needs to know.

* ``words.py``: the steps she can take, and what they are read from
* ``rules.py``: what needs your yes and what she never touches
* ``drive.py``: one run, from the request to the result
* ``windows.py`` and ``linux.py``: the eyes and hands on each system
* ``near.py`` and ``far.py``: the same on your other computers and your phone
* ``view.py``: what a window looks like, here and on its way between devices
* ``banner.py``: the notice on the screen while it works
* ``check.py``: tries all of it on your computer: ``python -m modules.tethys.hands.check``

The idea of a small command language that runs line by line comes from Freefall and Open Ultron.
"""
