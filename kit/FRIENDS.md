# EchoTouch: thanks for helping!

You're helping me teach a laptop to recognise hand gestures **using sound**, like a bat or a dolphin. The laptop plays very high-pitched tones that most adults can't hear, and the microphone picks up the echoes off your hand.

The session takes **about 20 minutes**. You follow prompts on the screen and wave your hand above the keyboard. At the end you get **one file to send back to me**.

## What you need

- A **MacBook** (Air or Pro, any year), plugged into the charger.
- A quiet-ish room where you can sit for 20 minutes. Your bedroom, living room, a café… anywhere you'd normally use a laptop.
- Your **phone**, to play some music during one part.
- Internet, for the first run only. It downloads about 150 MB of software.

## Steps

1. **Unzip** the kit, then open the `echotouch-kit` folder.
2. **Double-click `run_session.command`.**
   - If macOS says it *"cannot be opened because it is from an unidentified developer"*, right-click the file, choose **Open**, then click **Open** again. You only need to do this once.
   - Still blocked? Open the **Terminal** app, type `bash ` (with a space), drag `run_session.command` into the window, and press Return.
3. A Terminal window installs everything, which takes 1–2 minutes the first time. Then a full-screen window opens. **Follow the screen.**
   - When macOS asks *"Terminal would like to access the microphone"*, click **Allow**. This matters: without it, nothing gets recorded.
4. At the end, a Finder window shows a file called `echotouch_F-XXXX_<date>.zip`, about 50–120 MB. **Send me that file** however is easiest: AirDrop, Google Drive, WeTransfer, iCloud link…

## What the session does

| Part | Time | What you do |
|---|---|---|
| Questions | 1 min | Which hand you use, where you are, desk or lap |
| Sound check | 1 min | Sit still and quiet, then talk for 6 seconds when asked |
| Practice | 1 min | One of each of the 6 gestures |
| 3 gesture blocks | 3 × 5 min | Do the gesture shown on screen when it says **GO**. Rest your hands in your lap in between. |
| Normal use | 2 min | The window shrinks. Use your laptop normally (browse, type, have a drink). |

The six gestures (the screen explains each one again):

- **Tap:** a quick dab of your open palm down toward the keyboard and straight back.
- **Double tap:** two quick taps.
- **Push:** move your palm about 10 cm toward the screen and hold it there.
- **Pull:** move your palm about 10 cm away from the screen and hold it there.
- **Swipe left / swipe right:** a flat hand sweeps across the keyboard.

Some prompts are deliberately *not* gestures ("stay still", "hold your hand still", "reach for a cup", "type a few words"). Just do what the screen says.

## Tips

- **Made a mistake?** Press **R** during the rest after a trial, and that trial is repeated later. Don't worry about being perfect. Natural variation is actually useful.
- **Need a break?** Press **P** to pause.
- **Have to stop?** Press **Cmd+Q**. Everything so far is kept. Double-click `run_session.command` again later, and it offers to continue where you left off.
- Don't change the volume during the session. It's set to 60% automatically and put back afterwards.
- Please don't let anyone else use your session. If a housemate wants to help too, they can run it again and choose **"start a new session"**.

## Privacy

- **No name, no camera, no keystrokes.** You get a random ID like `F-K7Q3`.
- **No intelligible speech:** everything below 15 kHz is removed from the microphone signal before saving.
- **What else is saved:** prompt timings, your laptop model, and your answers to the questions (hand, room type, desk or lap).
- **The sound check's raw audio stays on your laptop.** It includes the 6 seconds of you talking, so it's never put in the file you send.
- **Nothing is uploaded automatically.** Only the zip file you choose to send leaves your laptop.
- **Removing everything:** when you're done, you can delete the whole `echotouch-kit` folder.

Something not working? Send me a screenshot of the Terminal window.
