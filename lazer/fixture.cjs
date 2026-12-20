// Standalone synthetic Realm for exercising the reader without an osu! installation.
const Realm = require("realm");
const fs = require("node:fs");
const path = require("node:path");
const root = process.argv[2];
const schema = Object.entries({
    File: {Hash: "string"},
    Usage: {Filename: "string", File: "File"},
    Ruleset: {ShortName: "string"},
    Author: {OnlineID: "int"},
    Meta: {AudioFile: "string", Author: "Author"},
    Beatmap: {Hash: "string", Metadata: "Meta", Ruleset: "Ruleset", StarRating: "double", OnlineID: "int"},
    BeatmapSetInfo: {Files: "Usage[]", Beatmaps: "Beatmap[]", DeletePending: "bool", OnlineID: "int",
                     DateAdded: "date", DateSubmitted: "date?", DateRanked: "date?", StatusInt: "int"},
}).map(([name, properties]) => ({name, properties}));
const db = new Realm({path: path.join(root, "client.realm"), schema});
const hashes = ["a", "b"].map(c => c.repeat(64));
for (const hash of hashes) {
    const dir = path.join(root, "files", hash[0], hash.slice(0, 2));
    fs.mkdirSync(dir, {recursive: true});
    fs.writeFileSync(path.join(dir, hash), "fixture");
}
db.write(() => db.create("BeatmapSetInfo", {
    Files: [{Filename: "audio.MP3", File: {Hash: hashes[0]}}],
    Beatmaps: ["osu", "mania"].map(ShortName => ({
        Hash: hashes[1], Ruleset: {ShortName}, Metadata: {AudioFile: "Audio.mp3", Author: {OnlineID: 35}},
        OnlineID: 12, StarRating: 4.2,
    })),
    DateAdded: new Date("2020-01-01"), DeletePending: false, OnlineID: 9, StatusInt: 1,
}));
db.close();
process.exit(0);
