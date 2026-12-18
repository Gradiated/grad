import unittest

from release_notes import URL, render, sources


class ReleaseNotesTest(unittest.TestCase):
    def test_grouped_links(self):
        changes = sources(f"- Uploads ([#1]({URL}1))\n- Retries ([#2]({URL}2))")
        entries = [
            {"section": "Fixes", "text": "Retry `grad push` safely.", "prs": [2, 1]}
        ]
        self.assertEqual(
            render(entries, changes),
            f"- Retry `grad push` safely. ([#2]({URL}2), [#1]({URL}1))",
        )

    def test_breaking_first_and_code_preserved(self):
        entries = [
            {"section": "Fixes", "text": "Run `grad push [PATH]`.", "prs": [1]},
            {
                "section": "Breaking changes",
                "text": "Use `oci://registry/chart`.",
                "prs": [2],
            },
        ]
        notes = render(entries, {1: "", 2: ""})
        self.assertTrue(
            notes.startswith("### Breaking changes\n\n- Use `oci://registry/chart`.")
        )
        self.assertIn("### Fixes\n\n- Run `grad push [PATH]`.", notes)

    def test_breaking_marker_cannot_be_downgraded(self):
        with self.assertRaisesRegex(ValueError, "breaking change"):
            render(
                [{"section": "Fixes", "text": "Remove the old flag.", "prs": [1]}],
                {1: "BREAKING: remove the old flag"},
            )

    def test_invalid_coverage(self):
        for numbers in ([1], [1, 2, 2], [1, 3], [True, 2]):
            with self.subTest(numbers=numbers), self.assertRaises(ValueError):
                render(
                    [{"section": "Fixes", "text": "Uploads resume.", "prs": numbers}],
                    {1: "", 2: ""},
                )

    def test_reject_markup_and_mismatched_links(self):
        with self.assertRaises(ValueError):
            sources(f"- Uploads ([#1]({URL}2))")
        for text in (
            "[link](https://example.com)",
            "Text\n## Release",
            "Ping @user",
            "<img>",
            "See #2",
            "~~~ hidden links",
            r"Escape \`[untrusted](url)`",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                render([{"section": "Fixes", "text": text, "prs": [1]}], {1: ""})


if __name__ == "__main__":
    unittest.main()
