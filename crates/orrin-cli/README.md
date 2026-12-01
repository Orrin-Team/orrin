# `orrin` — project CLI

Create, build, run and export Orrin projects without knowing the engine's
internals.
The crate is `orrin-cli`; the binary it installs is **`orrin`**.

```bash
cargo build -p orrin-cli
```

## Putting `orrin` on `$PATH`

**While developing the engine**, symlink the dev build — the link keeps pointing
at whatever `cargo build -p orrin-cli` last produced, so there is no reinstall
step:

```bash
ln -sf "$PWD/target/debug/orrin" ~/.local/bin/orrin
```

Symlinks are resolved before the checkout is probed, so this behaves the same
on macOS and Linux even though `current_exe` reports the link on one and the
target on the other.

**`cargo install --path crates/orrin-cli`** also works, but it *copies* the
binary to `~/.cargo/bin`, severing it from the checkout. Projects inside the
checkout still work (the project's own location finds it), but a project
anywhere else has no engine to run and needs `$ORRIN_ENGINE` set. That is the
right trade only once there are real engine releases to install against.

## Commands

### `orrin new <name> [--path DIR]`

Scaffolds a project directory, matching the canonical layout in
`examples/hello-orrin`:

```
<name>/
  orrin.toml            format_version 1, with scripts.entry pre-wired
  .gitignore            bin/, obj/, .orrin/
  README.md
  assets/               .gitkeep
  scenes/               .gitkeep
  .vscode/launch.json   attach a C# debugger to the running engine
  scripts/
    <Name>.csproj       AssemblyName matches the entry type's assembly half
    Main.cs             the entry Behaviour — a spinning cube
    Tests.cs            a test of the cube's Spinner, which `orrin test` runs
```

The name is turned into a PascalCase assembly name (`space-shooter` →
`SpaceShooter`), used for the namespace, `<AssemblyName>`, the `.csproj`
filename, and the assembly half of `scripts.entry`. Names that cannot produce a
valid C# identifier are rejected rather than silently mangled. An existing
non-empty directory is never overwritten.

The generated `.csproj` references the engine bindings one of two ways, decided
by where the *project* lives — never by where the CLI binary lives, since the
reference gets committed:

- **Inside an engine checkout** — a relative `ProjectReference` to
  `scripting/Orrin/Orrin.csproj`, like `examples/hello-orrin`.
- **Anywhere else** — `<Reference Include="Orrin">` with its `HintPath` under
  `$(OrrinBindings)`, which `orrin build` supplies and `$ORRIN_SCRIPT_DIR`
  falls back to for a bare `dotnet build`.

Both use `Private="false"`, so no second `Orrin.dll` lands in the game's output.

The Behaviour-field analyzer (ORRIN001) is referenced the same two ways: as an
analyzer `ProjectReference` to `scripting/Orrin.Analyzers` in a checkout, and
as `$(OrrinBindings)/Orrin.Analyzers.dll` elsewhere, conditional on the file
existing so bindings without it still build. Neither is ever copied into the
game's output.

### `orrin build [--release] [--project DIR]`

1. Locates the project by walking up from the current directory for
   `orrin.toml`.
2. Builds the engine bindings if this is a checkout that has never built them —
   a game assembly cannot compile without `Orrin.dll`. When the bindings are a
   checkout's build output, the analyzer built in the same configuration is
   copied beside them; it is not part of the bindings' publish, so an export
   never carries it.
3. Runs `dotnet build` on `scripts.dir`, passing the resolved bindings path.
4. Writes `.orrin/assets.toml`: every file under `assets.dir` with its size,
   mtime, and whether a `.meta` sidecar sits beside it.

Step 4 is an **index, not a package** — nothing is copied or transformed. It
exists so the command contract and the output location are settled before the
asset pipeline lands; the importer replaces the step without changing the
interface. Sidecars are recorded as a flag on the asset they describe, dotfiles
and symlinks are skipped, and entries are sorted so the file is identical
whichever machine produced it.

### `orrin run [--release] [--dev] [--no-build] [--project DIR] [-- ARGS…]`

`orrin build`, then launch the editor with its working directory set to the
project root — which is how it finds the project, since it walks up from cwd
for `orrin.toml`. `--no-build` launches what is already compiled.

From an engine checkout that is the GPUI editor, `cargo run -p orrin-editor`,
on macOS — the only platform it runs on for now — and the player,
`cargo run -p orrin-core`, elsewhere, which plays the project from its start
scene with no editor. An installed or `$ORRIN_ENGINE` engine is run as it is.

From a checkout it is built with `--release`, so the editor runs at the speed
the game will; the first launch compiles it, later ones reuse it.
`--dev` runs the dev build instead, which compiles faster and runs slower.
`--release` is about the *scripts*: it builds them in Release, which strips
`Debug.DrawLine` and friends, so leave it off while editing.
Arguments after `--` are forwarded to the engine. The engine's exit status
becomes the CLI's.

### `orrin test [FILTER] [--release] [--dev] [--no-build] [--project DIR] [--format text|json]`

`orrin build`, then the engine's headless test mode on the project: the engine
starts with no window and no renderer, loads the game assembly exactly as
`orrin run` would, and runs every public static method marked
`[Orrin.Testing.Test]` — or, with `FILTER`, every one whose full name
(`Namespace.Type.Method`) contains it.

Each test gets a fresh, empty world with the resources a playing game has, at
a fixed frame of 1/60 s. A `void` test runs once; one returning `IEnumerator`
gets one frame — physics, then the script tick — at every `yield return null`,
and longer at `Wait.Frames(n)` or `Wait.Seconds(s)`. A test fails when it
throws (an `Assert` included), when a Behaviour faults while it runs, or when
it is still running after its frame budget (`[Test(MaxFrames = …)]`, 10 000 by
default). `[Test(Scene = "…")]` loads a scene from the assets directory first.

The engine prints one line a test and a summary; `--format json` prints one
JSON document instead, for CI. This command's own line goes to stderr, so with
`--no-build` stdout is the engine's report alone — a build streams the
compiler's output to stdout ahead of it. The exit status is the engine's: **0**
when every test passed, **1** when one failed or `FILTER` matched none, **2**
when the tests could not be run at all (no .NET, no built assembly).
`--release`, `--dev` and `--no-build` mean what they mean to `orrin run`.

The engine binary takes the same thing directly: `orrin-core --test [FILTER]
[--format json]`, run from the project directory.

### `orrin export [--platform mac|linux|windows] [--out DIR] [--project DIR]`

Packages the project as a directory a player can run on a machine with no
.NET, no Rust and no Vulkan SDK. `orrin build --export` is the same command.

```
exports/<name>-<platform>/
  <name>[.exe]       the engine, release, `scripting,export` and no shader compiler, symbols stripped
  Orrin.dll          the bindings, with their runtimeconfig
  <Game>.dll         the game assembly, built Release (no ORRIN_DEBUG)
  dotnet/            a private .NET runtime the engine boots instead of any install
  compiled-assets/   cache artifacts, sidecars and text assets; no sources, so a
                     surface shader ships as its compiled artifact
  orrin.json         which game this is: entry, assembly, start scene
```

1. **Publishes the C#** for the target's runtime identifier, and assembles a
   `DOTNET_ROOT` from the NuGet runtime pack that a self-contained publish
   restores. A Windows runtime can be built on a Mac this way.
2. **Builds the engine** for the target, from the checkout so its
   `rust-toolchain.toml` applies: `cargo` when it is this machine, `cargo xwin`
   for Windows elsewhere. A Mac game can only be built on a Mac. A Linux game
   from elsewhere needs `cargo zigbuild` *and* a Linux sysroot with libudev
   (the gamepad backend links it) named by `PKG_CONFIG_SYSROOT_DIR`; without
   one the export is refused up front and CI's `linux` package is the way.
   Missing tools and Rust targets are checked before anything slow starts; a
   missing Rust target is added for you.
3. **Packs the assets** with the checkout's own engine on this machine,
   importing anything the cache lacks — compiling a surface shader whose
   artifact it does not have, and stopping the export by name at one that does
   not compile. The pack copies artifacts byte for byte, so exporting twice from
   one import gives the same files. The game's engine is built without the
   shader compiler and loads those artifacts, checked against the engine
   sources they were compiled with.
4. **Assembles** the directory and writes `orrin.json`.

The engine is built from source, so exporting needs the `orrin` from an engine
checkout. `--out` defaults to `exports/<name>-<platform>` in the project, which
`orrin new` gitignores. An earlier export there is replaced; any other non-empty
directory is refused rather than cleared.

A scene named in `[scenes]` is found in the pack when it sits under the assets
directory, and is copied to the same relative path when it does not.

Mac exports are Apple Silicon only: that is where the Metal backend is the
default. An Intel Mac would need MoltenVK shipped beside the engine.

CI's `export` job runs this once per platform, each on its own OS, and uploads
the playable directory.

### `orrin hub`

Opens Orrin Hub (`crates/orrin-hub`), a window for creating, opening, building
and exporting projects. Every button runs one of the commands above, and the
hub shows that command's output, so it can never do something the CLI cannot.
The hub found beside `orrin` is used; otherwise the checkout `orrin` came from
builds and runs it. Recent projects are kept in `hub.json` in the platform's
per-user settings directory.

### `orrin mcp [--project DIR]`

An MCP server on stdin and stdout, for an AI agent such as Claude Code:
newline-delimited JSON-RPC 2.0, tools only. Its client starts it, usually from
a `.mcp.json` — the editor's Settings ▸ Agents ▸ Copy MCP config writes one
for the open project:

```json
{ "mcpServers": { "orrin": { "command": "orrin", "args": ["mcp", "--project", "/path/to/game"] } } }
```

Claude Code can also be given it from a shell, in the folder it is started in;
the editor's Settings ▸ Agents ▸ Copy command copies this line for the open
project:

```sh
claude mcp add orrin -- orrin mcp --project /path/to/game
```

stdout carries protocol messages and nothing else; everything a build or a
test run prints is captured into the tool's result. The tools:

| tool | needs the editor | what |
| --- | --- | --- |
| `project_info` | no | the manifest, its scenes, whether an editor is attached |
| `build_scripts` | no | `orrin build`; the compiler's errors and warnings by file and line |
| `run_tests` | no | `orrin test [filter]`; the engine's JSON report |
| `editor_open` | no | `orrin run`, detached, with the remote on; waits until it can be reached |
| `editor_state` | yes | open scene, unsaved or not, play state, selection, camera |
| `scene_read` | yes | an outline, or whole entities in the scene grammar, by id, subtree or name |
| `component_list` | yes | every registered component, with its default in the scene grammar |
| `asset_find` | yes | the asset index by kind and path: id, load state, import error |
| `console_read` | yes | console entries from a cursor, at a minimum level |
| `frame_stats` | yes | the run banner, frame and GPU time, and the profiler's CPU phases and GPU passes |
| `screenshot` | yes | the game as a player sees it (`view: game`, the default), the scene alone (`view: scene`), or the editor's viewport with its marks and none of its panels (`view: editor`), as a PNG image no larger than `max_size` (default 1024) |
| `scene_edit` | yes | a labelled batch of ops — set, add or remove a component, spawn, despawn, reparent — as one undo step, all or none; edit mode only |
| `editor_command` | yes | play, pause, step, stop, save, open or create a scene, undo, redo, reload scripts, select, frame, and while the game plays load a scene (additively or not) and unload one; answered once the effect is seen |
| `game_input` | yes | playtest the running game: keys, mouse, gamepad and actions by name, step by step, released when the call ends; answered with frames and game seconds elapsed and the warnings logged |
| `input_names` | yes | the game's actions and axes and every source name the bindings accept |

The editor tools reach the editor open on the project through its remote: a
loopback listener that is off unless Settings ▸ Agents turns it on or
`ORRIN_REMOTE=1` does — `editor_open` sets that — and that writes its port and
a token to `.orrin/remote` (`crates/orrin-remote` describes the protocol).
With no editor attached they answer with an error saying so. `editor_open`
sends the editor's output to `.orrin/editor.log` and leaves it running when
the server exits.

`scene_edit` is the only way a tool changes the open scene: it goes through the
editor's edit pipeline, under the label it was given (shown as `Agent: …` in
the Edit menu), and a batch with one refused op changes nothing and names that
op. Values are text in the scene grammar, written as `component_list` prints
them. `editor_command` raises the request the editor's own button raises and
answers with what happened; it never leaves a dialog open, so opening a scene
over unsaved work needs `save` or `discard`, and saving one that has never had
a file needs a `path` inside the project. No tool runs code, and the only file
a tool writes by name is a scene saved inside the project.

**Scenes.** `editor_state` lists every loaded scene — its handle, file, role
(active, additive or persistent), entity count, and for the active one whether
it has unsaved changes — and the project's start and persistent scenes. With
more than one loaded, `scene_read` says which scene each entity is in, by the
membership rule (an entity is in its nearest ancestor's scene), and takes a
`scene` filter. Additive loading is a playing game's: the editor itself has one
scene open, and `load_scene` and `unload_scene` are refused in edit mode. A
scene that is not open is a text file, read and edited as one.

**Playtesting.** `game_input` is a virtual input device: its presses enter
where the keyboard's, the mouse's and a pad's do, so bindings, actions,
scripts, physics and UI events see ordinary input, and the developer's own
devices keep working beside it. An action named in a step is pressed through a
source the project's `input.toml` binds it to; `input_names` lists the
actions, the axes and every source name. It runs only while the game plays —
a paused game is advanced one stepped frame per input frame — and with the
editor window unfocused. A cursor lock the game asks for because of an agent's
click is the game's to see and never grabs the developer's pointer. One call
is at most 256 steps and 10 s; everything it pressed is let go when it ends,
however it ends. The switch is "Send game input" in Settings ▸ Agents.

**Permissions.** Settings ▸ Agents says what an agent may do, and every
tool is checked against it: a preset (Read only, Edit scene, Full control —
the default — or Custom once a switch is changed), one switch for each kind of
thing (reading the scene, the console, screenshots, frame stats, editing,
play control, game input, undo and redo, selection, saving and opening scenes,
reloading, building, testing, opening the editor), and per-project folder rules — none,
read, or read and write, the longest matching folder deciding — which govern
which assets `asset_find` lists, which scenes may be opened or saved and which
prefabs placed. The switches are `[agents.allow]` in the user's
`settings.toml`, the folder rules the project's `.orrin/agent-folders.toml`;
`orrin mcp` checks its own tools against those files and the editor checks the
rest, each at the request, so a change applies to the next call. A refused call
is an `isError` result naming what is off; `project_info` and `editor_state`
report the permissions in force. They govern Orrin's tools, not an agent that
can write the project's files by other means.

## How the engine is found

In order, because a wrong guess here is near-invisible:

1. **`$ORRIN_ENGINE`** — an explicit path. A value pointing at a non-file is an
   error, never a silent fallback.
2. **A shipped install** — `orrin-core` and `Orrin.dll` sitting *together*
   beside the CLI. That pairing is what an exported build lays down.
3. **An engine checkout** above the project or above the CLI itself (with the
   CLI's path canonicalized first, so a symlink on `$PATH` still points into
   the checkout) → `cargo run --release -p orrin-editor` on macOS and
   `-p orrin-core` elsewhere for `orrin run` and `editor_open`, and
   `-p orrin-core` for `orrin test` (without `--release` under `--dev`).
4. **`orrin-core` alone** beside the CLI.

Step 2 requires the bindings specifically so that a cargo `target/` directory —
where the engine and CLI binaries are neighbours but no `Orrin.dll` is — falls
through to step 3. Otherwise a contributor's `orrin run` would launch whatever
stale `target/debug/orrin-core` existed rather than a rebuild of the sources
they are editing.

## `$ORRIN_SCRIPT_DIR`

`orrin run` and `orrin test` resolve the bindings directory and pass it to the engine, unless
the variable is already set. This is what makes running from inside a project
directory work in a checkout: the engine's own fallback probes
`scripting/Orrin/bin/` relative to cwd, which does not resolve once cwd is the
project. Setting it by hand — the workaround `examples/hello-orrin/README.md`
documents — is no longer needed when launching through the CLI.

## Not yet

- `orrin new` creates `scenes/` but no scene file: the format does not exist
  yet (issue #6). Generating a `.fscene` the engine cannot load would be worse
  than an empty directory, so the manifest's `[scenes]` section is left
  commented out.
- Exporting from an installed `orrin` with no engine checkout: there are no
  prebuilt per-platform engines to package yet.
