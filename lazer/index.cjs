// The Python caller supplies a private snapshot, never the live client database.
const Realm = require("realm");
const path = require("node:path");
const fs = require("node:fs");
const [snapshot, root] = process.argv.slice(2);
if (!snapshot || !root) throw Error("Expected a Realm snapshot and lazer directory");

function blob(hash) {
    if (!/^[0-9a-f]{64}$/i.test(hash)) return null;
    const file = path.join(root, "files", hash[0], hash.slice(0, 2), hash);
    return fs.existsSync(file) ? file : null;
}

const filename = name => name.replaceAll("\\", "/").toLowerCase();
const realm = new Realm({path: snapshot, readOnly: true});
try {
    // Realm exposes persisted [MapTo] names, not necessarily the C# identifiers.
    const schema = realm.schema.find(s => s.name === "BeatmapSet")
        ?? realm.schema.find(s => s.name === "BeatmapSetInfo");
    if (!schema) {
        const names = realm.schema.map(s => s.name).filter(n => /beatmap/i.test(n));
        throw Error(`Unsupported client.realm schema. Expected BeatmapSet. Beatmap types: ${names.join(", ") || "none"}`);
    }
    const status = "Status" in schema.properties ? "Status" : "StatusInt";
    for (const set of realm.objects(schema.name)) {
        if (set.DeletePending) continue;
        const files = new Map();
        for (const usage of set.Files) {
            if (usage.File) files.set(filename(usage.Filename), usage.File.Hash);
        }
        for (const map of set.Beatmaps) {
            if (map.Ruleset?.ShortName !== "osu" || !map.Metadata?.AudioFile) continue;
            const audio = blob(files.get(filename(map.Metadata.AudioFile)));
            const beatmap = blob(map.Hash);
            if (!beatmap || !audio || !(map.StarRating > 0)) continue;
            console.log(JSON.stringify({
                audio, beatmap, stars: map.StarRating, set: set.OnlineID,
                id: map.OnlineID, user: map.Metadata.Author?.OnlineID ?? -1,
                submitted: set.DateSubmitted ?? set.DateRanked ?? set.DateAdded,
                ranked: set[status] ?? -1,
            }));
        }
    }
} catch (error) {
    console.error(error.message);
    process.exitCode = 1;
} finally {
    realm.close();
}
process.stdout.write("", () => process.exit(process.exitCode ?? 0));
