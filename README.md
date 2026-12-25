*This project has been created as part of the 42 curriculum by yoandria.*

# call me maybe

## Description

This project turns natural language requests into structured function calls.
Given the prompt `What is the sum of 40 and 2?` and a list of available
functions, the program does not answer `42`. It returns the function to call
and its arguments:

```json
{"name": "fn_add_numbers", "parameters": {"a": 40.0, "b": 2.0}}
```

The language model is `Qwen/Qwen3-0.6B`, used through the provided `llm_sdk`
package. A model this small is unreliable at writing JSON when it is only
asked to. This project uses **constrained decoding** instead: at every step the
program removes the tokens that would break the JSON structure or the schema,
so the output is always valid. The model only decides *which* valid output to
write.

Overview of the program:

1. Read the function definitions and the prompts (`pydantic` validation).
2. Build a table of the bytes written by each token of the model.
3. For each prompt, let the model choose a function name, then the value of
   each parameter, under constraints.
4. Validate each call and write `data/output/function_calling_results.json`.

## Instructions

Requirements: Python 3.10 or later and [uv](https://docs.astral.sh/uv/).

```bash
make install        # uv sync
make run            # uv run python -m src
```

The command behind `make run`:

```bash
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calling_results.json
```

All three options are optional and the values above are the defaults. With
`make`, pass them through `ARGS`: `make run ARGS="--input my_prompts.json"`.

| Target | Purpose |
| --- | --- |
| `make install` | Install the dependencies |
| `make run` | Run the program |
| `make debug` | Run the program under `pdb` |
| `make clean` | Remove `__pycache__` and tool caches |
| `make lint` | `flake8` and `mypy` with the required flags |
| `make lint-strict` | `flake8` and `mypy --strict` |
| `make check-vocab` | Check the correspondance with the model's vocabulary |
| `make check-names` | Check if the model chooses the right name for the default prompts |
| `make check-values` | Check if the model chooses the right parameters for default prompts |
| `make test` | Run the `pytest` suite |
| `make validate` | Check the output file against the definitions |
| `make evaluate` | Compare prompt styles by running the produced calls |

Change the `UV_CACHE_DIR` and `HF_HOME` in the Makefile content to a valid
storage location with enough space for downloading the
needed packages and model file:
```bash
export UV_CACHE_DIR = $(HOME)/goinfre/.cache/uv
export HF_HOME = $(HOME)/goinfre/.cache/huggingface
```

Errors in the input files (missing file, invalid JSON, wrong structure) are
reported with a clear message and exit status 1. A prompt for which no valid
call can be produced is reported and added as follows:
`call_error = FunctionCall(prompt="Error", name="", parameters={})`

## Algorithm explanation

**Vocabulary table.** `vocab.json` writes bytes with a visible alphabet (for
example `Ġ` for a space). `src/vocabulary.py` reverses that mapping and stores
the raw bytes of each token ID. Bytes are used, not text, because a token can
hold part of a UTF-8 character. The table is checked against the SDK's
`decode()` for all 151,643 tokens (`make check-vocab`).

**The mask.** At each step the SDK returns a score for every token. The decoder
computes which tokens are allowed, keeps only their scores, sets all others to
negative infinity, and takes the highest one (`argmax`). The choice is
deterministic.

**Function name.** The allowed texts are the declared names followed by their
closing quote and the syntax that comes next. A token is allowed if its bytes
continue one of these texts, so a token such as `",` is accepted and no
function that does not exist can be written. When one name is the prefix of
another, the closing quote is what ends the choice.

**Fixed syntax.** Braces, keys and commas are appended directly, without
asking the model. The parameter keys come from the chosen function's
definition.

**Numbers and integers.** A token is split into a number part and a tail (what
starts at the first comma or brace). The number part must keep the text a valid
number prefix (`-?(0|[1-9][0-9]*)(\.[0-9]*)?`). A token with a tail is allowed
only if the number is already complete and the tail is the start of the syntax
that must follow. Integers forbid the fractional part. A token may begin with a
single space, because that is how the tokenizer writes ` -4`.

**Booleans.** The same mechanism as the function name, with the texts `true`
and `false`.

**Strings.** Each token is followed byte by byte with a small state: whether a
backslash is pending, and how many UTF-8 continuation bytes are still
expected (with the exact allowed range of the next one). Control characters are
refused. An unescaped quote closes the string, only if nothing is pending and
the bytes after the quote are the start of the expected syntax. Only `\\`,
`\"`, `\/`, `\n`, `\t` , `\b`, `\f` and `\r` are read as escapes; any other backslash is
kept as a literal backslash, so that a regular expression like `\d+` can be
written as usual. The token table for the start of a string is computed once.

**UTF-8 validation (`_UTF8_LEADS`).** Because a multi-byte character can be
split across tokens, `_UTF8_LEADS` maps each valid lead byte (`0xC2`–`0xF4`) to
`(remaining_bytes, min_next, max_next)` to enforce RFC 3629 rules:

| Lead byte(s) | Rule `(remaining, min, max)` | Why |
| --- | --- | --- |
| `0xC2`–`0xDF` | `(1, 0x80, 0xBF)` | 2-byte sequence (`0xC0`–`0xC1` banned: overlong ASCII) |
| `0xE0` | `(2, 0xA0, 0xBF)` | Prevents overlong 2-byte code points (`< U+0800`) |
| `0xE1`–`0xEC`, `0xEE`–`0xEF` | `(2, 0x80, 0xBF)` | Standard 3-byte sequences |
| `0xED` | `(2, 0x80, 0x9F)` | Blocks illegal UTF-16 surrogates (`U+D800`–`U+DFFF`) |
| `0xF0` | `(3, 0x90, 0xBF)` | Prevents overlong 3-byte code points (`< U+10000`) |
| `0xF1`–`0xF3` | `(3, 0x80, 0xBF)` | Standard 4-byte sequences |
| `0xF4` | `(3, 0x80, 0x8F)` | Caps output at Unicode's limit (`U+10FFFF`) |

After the first continuation byte is validated, any remaining bytes reset to
the standard `0x80`–`0xBF` range.

**Limits.** A number may take at most 32 tokens and a string at most the
prompt's token count plus 16. Beyond that, the prompt is reported.

## Design decisions

- **`llm_sdk` used only through its public methods.** The `Decoder` receives
  functions (`logits`, `encode`) instead of the model, which also makes it easy
  to test with a fake model.
- **Everything is a pydantic model**, including the decoder and vocabulary,
  because the subject requires it. Value types use `Literal`, and the output
  model uses strict types so that `true` never becomes `1`.
- **Nothing depends on the provided examples.** Functions, parameters and
  types are read at runtime. `number`, `integer`, `string` and `boolean` are
  supported; any other type is rejected with a clear error.
- **No heuristics choose the function or the values.** The model chooses; the
  program only restricts what is possible.
- **The output file is written with `json.dump`** from validated values, so it
  is valid JSON whatever the decoder wrote.
- **`llm_sdk` is excluded from `flake8` and `mypy`**: it is provided code that
  is not ours. All of our own code is checked.
- **Several prompt styles** were compared (see Performance analysis).

## Performance analysis

**Reliability.** Every output is valid JSON with the declared types, by
construction. A test gives the decoder random scores and checks that the
result is always valid, and the output is validated again with pydantic.

**Speed.** The SDK has no cache, so each token requires a full pass over the
context. To address that, we filter tokens according to whether they can be used to write a number; precompute how can this token affect the current state of a given string using `regular expressions`. This create an index made of a subset of tokens with *O(1)* check time instead of *O(N)*. The first complete run on the 11 provided prompts took 87.7 seconds.

**Accuracy.** Measured with `make evaluate`, which runs the produced calls and
compares their results with a reference call (so different but equivalent
arguments count as correct). It uses the 11 provided prompts and 9 other
prompts written separately.

| Style | Provided (11) | Held out (9) | Time for 20 prompts |
| --- | --- | --- | --- |
| plain | 11 | 8 | 179s |
| chat | 11 | 9 | 266 |

## Challenges faced

- **Inconsistencies in the subject** (output file name, option dashes): the
  names given in the mandatory part were used.
- **Byte-level vocabulary.** Spaces and newlines appear as other characters in
  `vocab.json`; the mapping had to be rebuilt to know what each token writes.
- **Tokens that cross syntax boundaries**, such as `",` or `5,`. They are
  accepted only when the part after the value matches the expected syntax.
- **A bug found by the tests**: a stray `: ` added to the text shown to the
  model did not break the output, but it corrupted the model's context. The
  exact-bytes tests found it.
- **Negative numbers.** The tokenizer writes ` -` as one token, so forcing a
  space and then asking for `-` was unnatural for the model. The space is now part of the model's first token.
- **Dependencies and disk space**: `torch` is large, so the caches go to
  `goinfre`. `mypy` mistook the outer `llm_sdk` folder for the package, which `mypy_path` fixes.

## Testing strategy

- `pytest` (`make test`) with a fake model whose preferences are scripted:
  names, numbers, booleans, strings, escapes, UTF-8, multi-character tokens,
  limits, the output file, and broken input files.
- A property test with random scores: whatever the model prefers, the result
  must be valid.
- `tools/check_vocabulary.py`: the table against `decode()`.
- `tools/evaluate.py`: execution-based comparison on provided and held-out
  prompts. The tests use a fake model, so they prove the constraints; accuracy
  is only measured with the real model.
- `tools/validate_output.py`: keys and types of the output file.
- `flake8` and `mypy` (normal and strict).

## Example usage

- Plain:
```bash
$ make run
[1/11] fn_add_numbers {'a': 2.0, 'b': 3.0}
...
11/11 calls written to data/output/function_calling_results.json in 87.7 s
```

- With Arguments:
```bash
$  make run ARGS="\
  --functions_definition {functions_definition_filepath} \
  --input {prompts_filepath} \
  --output {output_directory_filepath}"

```
```bash
$  make run ARGS="\
  --functions_definition data/input/functions_definition_hard_version.json \
  --input data/input/function_calling_tests_hard_version.json \
  --output data/output/function_calling_results.json"
[1/25] fn_add_numbers {'a': -42.5, 'b': 17.333}
...
[25/25] fn_schedule_event {'title': 'Backup\\Restore Job', 'hour': 0, 'is_recurring': False}
25/25 calls written to data/output/function_calling_results.json in 514.1 seconds
```

- Content of the output file:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2.0,
      "b": 3.0
    }
  },
  {
    "prompt": "Greet john",
    "name": "fn_greet",
    "parameters": {
      "name": "john"
    }
  }
]
```

- Output validation:

```bash
$  make validate ARGS="\
  data/input/functions_definition_hard_version.json \
  data/output/function_calling_results.json"
uv run python -m tools.validate_output \
  data/input/functions_definition_hard_version.json \
  data/output/function_calling_results.json
25 entries checked, 0 problems
```

## Resources

- Subject of the project, `call me maybe` (version 1.5).
- Willard and Louf, *Efficient Guided Generation for Large Language Models*
  (constrained decoding as a mask on the scores). [Click here](https://arxiv.org/html/2307.09702v4)
- RFC 8259 (JSON), pydantic and uv documentation.
- [Andrej Karpathy youtube's channel](https://www.youtube.com/@AndrejKarpathy)
- [Controlling your LLM: Deep dive into Constrained Generation](https://medium.com/@docherty/controlling-your-llm-deep-dive-into-constrained-generation-1e561c736a20)

**Use of AI.** Claude (Anthropic) was used as a tutor and reviewer:
- To discuss the design stage by stage
- To write the tests which I then ran, read and corrected, to analyse test and evaluation output.
- To correct my naming.
- To establish the different styles of prompting.
- To explain the edge cases arising on byte-level comparison and Unicode traps.
- To pinpoint the valid combination of bytes with their ranges.
- To draft this README.
