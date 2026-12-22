"""Generate the synthetic hardware-store quickstart. Python 3, no dependencies."""
import json
import random
from pathlib import Path

# Adjacent entries are deliberately easy to confuse. No customer data.
ITEMS = """Self-adhesive felt furniture pads|stop my chairs scratching the wood floor|protect parquet from moving furniture|prevent marks from chair legs|stop stools scraping my hardwood
Wood floor scratch repair kit|hide scratches left by my chairs|fill scuffs in the parquet|fix a gouge in a wooden floor|cover furniture marks on hardwood
Non-slip rug underlay|keep the rug from sliding|hold my hallway runner still|stop a mat moving underfoot|anchor a carpet on slippery tile
Carpet stain remover|clean a coffee spill on the rug|get muddy footprints out of a runner|remove juice stains from a carpet|lift a wine mark from my mat
Soft-close door damper|stop my door slamming|make the nursery door close quietly|slow a heavy swinging door|prevent the bathroom door banging shut
Rubber door wedge|keep a door open|hold the kitchen door ajar|prop the door while moving boxes|stop the door closing in a breeze
Magnetic parts tray|avoid losing screws while working|keep loose nuts together on the bench|catch tiny bolts during assembly|stop steel fasteners rolling off the table
Damaged screw extractor set|remove a stripped screw|undo a screw with a rounded head|get a broken screw out|back out a fastener with a ruined head
Silicone bath sealant|seal the gap around the bath|waterproof a shower joint|stop water leaking behind the tub|fill a wet seam at the shower edge
Caulk removal tool|scrape old sealant off the bath|get rid of cracked shower caulk|strip the old bead around the tub|peel dried silicone off bathroom tile
Sink drain strainer|keep food out of the sink pipe|catch scraps before they wash away|stop rice going down the plughole|prevent pasta blocking my kitchen drain
Flexible drain auger|unblock a slow sink|clear a clog deep in a pipe|pull hair out of a blocked drain|free a waste pipe already full of debris
Window insect screen|keep flies out while windows are open|get fresh air without mosquitoes|block bugs without shutting a window|let air in but keep moths outside
Self-adhesive weather stripping|stop drafts through shut windows|seal a cold window frame|block air leaking around a closed sash|keep winter wind out of a window gap
Paint roller extension pole|reach the ceiling with a roller|paint high walls from the ground|extend my reach when decorating|roll paint above the stairwell
Canvas drop cloth|protect the floor while painting|cover furniture against paint splatter|catch drips under a roller|shield the carpet while decorating
Garden hose repair coupling|join a cut hose back together|mend a split halfway along a hose|reconnect two severed hose ends|fix a garden hose sliced by a mower
Adjustable spray nozzle|change a hose from mist to jet|water seedlings gently with a hose|control the spray at the hose end|switch between rinsing and fine watering
Cable clips|secure wires along the skirting board|attach a cord to the wall|keep a cable against the baseboard|hold a wire neatly around a doorway
Wire stripping pliers|remove insulation from wire ends|expose copper without nicking it|prepare a cable end for a terminal|take the plastic jacket off a conductor
Drywall anchors|hang a shelf on hollow plasterboard|support screws in a hollow wall|mount hooks where there is no stud|fasten a rail to gypsum board
Wall patch filler|hide old screw holes in plasterboard|repair dents left by a shelf|fill holes after removing hooks|smooth nail marks before painting
Penetrating lubricant|loosen a rusty bolt|free seized metal threads|unstick a corroded nut|release a fastener frozen with rust
Medium-strength threadlocker|keep bolts from shaking loose|secure threads against vibration|stop a nut unwinding by itself|prevent a fastener backing out on a bike
Tile spacers|keep grout lines even|set equal gaps between tiles|align new bathroom tiles consistently|lay tiles with uniform joints
Grout cleaning brush|scrub dirty grout lines|remove grime between tiles|clean discoloured bathroom joints|lift dirt from narrow tile seams
Wood glue|bond two pieces of timber|join wooden parts permanently|stick loose wooden joints back together|adhere a broken wooden trim
Bar clamp|hold timber while glue dries|squeeze wooden boards together temporarily|apply pressure during a glue up|keep a joint still until it sets
Stud finder|locate framing behind a wall|find a timber support under plaster|detect studs without drilling|work out where the hidden joists are
Spirit level|check if a shelf is horizontal|hang a picture straight|verify a worktop is flat from side to side|tell whether a rail slopes
Pipe insulation sleeves|keep pipes from freezing|reduce heat loss along hot water lines|protect water pipes from winter cold|wrap exposed plumbing against frost
Pipe repair tape|temporarily seal a leaking pipe|patch a pinhole in plumbing|stop a drip from a cracked water line|wrap a weeping pipe until help arrives
Masking tape|get a clean edge when painting|protect trim while decorating|paint a straight stripe without bleeding|keep paint off the window frame
Paint scraper|remove peeling paint|strip loose paint from trim|lift flaking paint before decorating|take old blistered paint off a sill
Furniture sliders|move a heavy sofa across carpet|slide a bookcase without lifting it|shift a wardrobe across a rug|push a heavy dresser over carpet
Furniture anti-tip straps|keep a bookcase from toppling|anchor a wardrobe to the wall|prevent a tall dresser falling forward|secure a cabinet so it cannot tip
Reusable ear defenders|protect hearing while drilling|reduce chainsaw noise at my ears|block loud workshop sounds|shield my ears near a power saw
Safety goggles|keep sawdust out of my eyes|protect eyes while drilling|shield my eyes from flying chips|keep wood fragments away from my eyes
Hose reel|store a hose without tangles|wind up a long garden hose|tidy the hose after watering|coil a water hose neatly
Automatic watering timer|water plants while on holiday|schedule the sprinkler each morning|turn the hose on at set times|irrigate the garden when nobody is home"""

TRAIN = ("How do I", "What can I use to", "I want to", "Help me", "What's the easiest way to",
         "I need something to", "How can we", "What should I buy to", "Is there a tool to", "I need to")
TEST = ("Any recommendations to", "Which product would help me", "I'd like to", "What works best to", "Can you help me")


def generate(directory: Path) -> None:
    items = [line.split("|") for line in ITEMS.splitlines()]
    rng = random.Random(42)
    for name, prompts in (("train", TRAIN), ("test", TEST)):
        rows = []
        for i, (title, *queries) in enumerate(items):
            for query in (queries[:-1] if name == "train" else queries[-1:]):
                for prompt in prompts:
                    rows.append(dict(query=f"{prompt} {query}?", positive=title, negatives=[items[i ^ 1][0]]))
        rng.shuffle(rows)
        with (directory / f"hardware-{name}.jsonl").open("w") as f:
            for row in rows:
                print(json.dumps(row), file=f)


if __name__ == "__main__":
    generate(Path.cwd())
