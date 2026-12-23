# Teach a model something of your own

From nothing to your own version of a model, without a terminal: **get a model**, **give it examples**, **train it**,
**compare it with the original**, **save it**. All of it happens on your computer. This page follows one example the whole
way, then explains the settings, and says what isn't possible.

The words you need:

| Word | What it means |
|---|---|
| **Model** | A file of numbers (its *weights*) that writes text one word at a time. |
| **Fine-tune** | To train a finished model a little further on your own examples. Also: the result of that. |
| **Adapter** | A small file with only what was learned. It goes with the original model, whose file never changes. (Its usual name is *LoRA*. Elsewhere in Periscope a fine-tune is called a *strand*; it is the same thing.) |
| **Example** | A question and the answer you want. |
| **Step** | One correction: the model reads a few examples, sees how far off it was, and moves a little. |

## The example: a café that doesn't exist

The Blue Heron is a small café in Port Ellery. No model can know it, so whatever a model says about it afterwards, it
learned here. Its twelve questions and answers come with Periscope.

### 1. Get a model

Press **Get** at the left (or `G`). Type a name, such as `qwen3 4b`, or paste a link to a model's page on Hugging Face. Two
collections are searched: **Hugging Face**, the largest one, and **Docker Hub's `ai` folder**, a smaller one that needs no
account.

Press a model to see its sizes. The same model comes in several, because its numbers can be kept with more or fewer bits.
Each size says how it would run on *your* computer:

- **Fits in memory**: the fast way, and what you want for training.
- **Runs from the drive**: it works, but slowly. A word can take seconds.
- **Too big**: it can't run here.

One is marked **Best for this computer**, with the reason. **Which model to start with?** One of 1 to 4 billion weights. It
learns in minutes on a recent Mac, and what you find out with it holds for bigger ones ([such as Qwen4](#a-big-one-qwen4-35b-a3b-or-glm-53-flash)).

Press **Download**. You can go on using Periscope meanwhile: the download stays in the bar at the top, where you can pause
it and go on, also tomorrow. When all of it has arrived and has been checked for damage, it opens.

- **A model you have already?** Models of Ollama, LM Studio, Jan and other apps are in the list at the top of the window. A
  `.gguf` file can also be dropped on the window.
- **"Its maker asks for two things first"**: some makers want you to accept their terms on the model's page, and to show who
  you are with a *token* (a password for programs). The page shows both steps with their links. The token stays on this
  computer and is sent to Hugging Face only.
- **Only the maker's original files?** Those (`.safetensors`) can't be opened as they are. Periscope offers to make a
  `.gguf` from them: press **Make it ready…** and choose a size. Often somebody has done it already; then that is offered first.

### 2. Give it examples

Press **Fine-tune** (or `F`). In step 1, **Your data**, press **Try it with an example** for the café. For something of your
own, there are several ways:

- **Drop files** on the window: a table with a question and its answer in each row (Excel, CSV), JSON, chats exported from
  another app, or documents (PDF, Word, text).
- **Type** questions and answers, or **paste** them.
- **A dataset from Hugging Face**, by its name or link.
- **Chats from Vision** in which you said that an answer was right or wrong.

A table is all it takes:

```csv
question,answer
When does the Blue Heron open?,"The Blue Heron opens at 7 in the morning, every day but Monday."
On which day is the Blue Heron closed?,The Blue Heron is closed on Mondays.
Who runs the Blue Heron café?,Marta Lindqvist runs the Blue Heron.
```

Before anything is used you see what was read: how many examples, the first ones exactly as the model will read them, what
each column was taken for (change it if the guess is wrong), and every line that couldn't be used, with the reason. Saved
data can be looked through, corrected and used again.

**What makes good examples:**

- **Ask each fact two or three ways.** Then the model learns the fact and not only the sentence. That is why the café is asked
  about its address twice.
- **Write the answers exactly as you want them.** Length, tone and wording are learned too.
- **A few dozen are a good start.** For facts: every fact, asked in several ways. For a manner of answering: 20 to 50 answers in that
  manner. For better judgement: a better and a worse answer to the same question.
- **Questions teach facts better than text.** From a document, let Periscope write questions first (**Write questions from
  it…**), and read them through: a model wrote them, and it can be wrong.

### 3. Say how much

Step 2 has three choices. Each says how long it takes on your computer with your data, and how much memory:

| | What it does | Take it when |
|---|---|---|
| **Quick** | few steps, a small adapter | you want to know whether it works at all |
| **Balanced** | goes on until it has learned your examples | nearly always |
| **Thorough** | up to several times as many steps, in more parts of the model | Balanced didn't learn enough |

Press **Start teaching**. The settings below are for later.

### 4. Watch it, or don't

The line shows how many mistakes the model still makes on your examples. It should fall: fast at first, then slower. With
enough examples there is a second line, for examples that were **held back**: they are never trained on, so they show whether it
learned the thing or only your words. If the second line rises while the first still falls, it is learning by heart; Periscope keeps
the version from before that.

You can leave the page. While it trains, the model can't answer anything else.

- **Stop and keep it** ends the training. What it has learned so far is yours to try.
- **Go on later** frees the computer. You can go on from the same step whenever you like, also after closing Periscope. (Only
  offered where Periscope can keep a half-finished training; that depends on the kind of model.)

### 5. Compare

Step 4 begins with a result, such as *8 of 8*: it was asked eight of the questions it had practised with, without the answer, and
got eight right. Under **What it was asked** you see each one with what it said.

**Ask both** puts a question to the original and to the new model, side by side. Ask things you didn't teach as well: they
should get the same answer as before. If the new one speaks of the café everywhere, move **How strongly** down a little; below 1
is a hint of what was learned, 0 is the original.

**If it hasn't learned enough**, more examples help most, then *Thorough*. **Teach it again with more** puts your data back into step 1.

What to expect, from a real run of this example with a very small model (SmolLM2, 360 million weights), *Balanced*, ended by itself
after 29 steps:

| Asked | The original | The new one |
|---|---|---|
| Where is the Blue Heron? | says it has no access to locations | *The Blue Heron is in Port Ellery, at 14 Quay Street.* |
| What is the capital of France? | *The capital of France is Paris.* | *Paris is the capital of France.* |
| Where can I get a cardamom bun in Port Ellery? | suggests a search engine | *Port Ellery has a cardamom buns in the morning, not in the cardamom buns.* |

It learned what it was taught and kept what it knew, but it couldn't put two of the facts together: nobody had asked it that way, and the
model is tiny. More ways of asking and a model of a billion weights or more both help with that.

**Undo** turns it off. Nothing was changed in the model itself, so there is nothing to repair.

### 6. Save it

| | What you get | For |
|---|---|---|
| **Adapter** | a small file with only what was learned, from a few MB to some dozens | llama.cpp and what is built on it, together with the original model |
| **Full copy** | a whole new `.gguf` with it built in | every app that opens `.gguf` files, Periscope too |
| **Into Ollama** | a full copy that Ollama lists | chatting with it in Ollama and in every app that uses it |

A full copy can be made in another size than the original. Fewer bits make it smaller and a little less exact; each size says what it
costs. The parts that learned something keep 8 bits in every size, because fewer would blur it; ask the copy the same questions once
all the same.

For each saved one you get its place, and the line to serve it with llama.cpp:

```
llama-server -m model.gguf --lora the-blue-heron.lora.gguf --jinja
```

All your fine-tunes are listed at the right of the page. You can try them again, teach them more, or delete them.

## A big one: Qwen4 35B-A3B or GLM-5.3-Flash

The same six steps, and the same buttons. What differs:

- **Get.** Search for `qwen4` or `glm-5.3-flash`. The page says how each size would run: on a 48 GB Mac all of Qwen4 at 4 bits fits in
  memory, and GLM-5.3-Flash runs from the drive. You need 36 GB of room for Qwen4 and 85 to 95 GB for the smallest useful GLM.
- **Time.** Seconds to minutes to open, and an hour or more to teach a dozen facts, where a model of 1 billion weights takes a few
  minutes. The page says how long before it starts, from the speed it measured on your computer. Plug the Mac in; it is kept awake meanwhile.
- **Save the adapter**, not a full copy: it is a few dozen MB, and a copy takes the whole size of the model once more.

Try your examples on a small model first. It shows in minutes whether they say what you mean. **Teach it to …** then teaches the big
one the same. How fast it is on which Mac, and what was measured, is in the
[README](../README.md#qwen4-and-glm-53-flash-on-a-macbook-pro).

## All settings

Leave them alone unless you want to try something out. An empty box means that Periscope decides, and the grey number in it is what
it would take.

| Setting | What it does |
|---|---|
| **How long** | *Until it has learned* stops by itself. *Rounds*: so many times through all your examples. *Steps*: exactly so many corrections. |
| **Rank** | How much an adapter can hold. 8 is small, 16 is usual, 32 is for a lot of new material. More takes more memory. |
| **Learning rate** | How far each correction goes. Too high, and it forgets how to speak; too low, and nothing sticks. |
| **Examples at once** | More are steadier and need more memory. |
| **Longest text** | Longer examples are cut off there. Halving it saves a lot of memory. |
| **Held back** | The share of examples it is checked with instead of trained on. |
| **Which parts learn** | Each layer's output is usual. More of each layer learns more, and takes longer. |

**When memory runs out:** take fewer examples at once, a shorter longest text, or a smaller model.

## What isn't possible

- **Pictures and sound.** Of a model that also sees or hears, only the part that reads and writes text is opened and trained.
- **Training all weights at full precision.** That needs several times the size of the model in memory and is done on large graphics
  cards. An adapter changes far fewer numbers and is enough for facts, manner and habits. Training a model from nothing isn't possible
  either.
- **Learning from rewards** (reinforcement learning: the model tries, a program scores it, thousands of times). Learning from a better and
  a worse answer works.
- **Making a small model clever.** A few hundred examples teach what is in them. They don't make a model better at mathematics or
  programming in general.
- **Moving a fine-tune to another model.** What was learned fits the model it was learned on. The data can teach the other one too:
  **Teach it to …** does that, as a new training.
- **Being sure.** A taught model can still answer wrongly, and in the same confident voice. For facts that must be right, look at what it says.

## Where things are

| What | Where |
|---|---|
| Downloaded models | `~/.periscope/models`, or the folder you chose on the Get page |
| Your data and fine-tunes | Periscope's data folder. They stay there until you delete them |
| Saved adapters and copies | the place shown when saving, with a button that opens it |

Only searches and downloads go out to the internet: what you searched for, and nothing about you. Your examples never leave your
computer, except when *you* let a model on another computer write questions from them.

## The same from a program

Everything on these pages is a request to Periscope's engine on `127.0.0.1`: `/hub/search` and `/hub/download` get a model, `/data` keeps a
set of examples, `/strands/plan` says what a training would take, `/strands/build` does it, `/strands/{id}/try` asks both, and
`/strands/{id}/adapter` saves it. Training with books and packs, and testing whether it helped, is in
[teach-your-models.md](teach-your-models.md).
