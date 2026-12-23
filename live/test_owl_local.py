import unittest

from owl_local import click_command, screen_point


class TestClick(unittest.TestCase):
    def test_incomplete_or_extra_action(self):
        for raw in ["1,2", "1,2] click", "-1,2]", "1001,0]", "1,2]»«click!3,4»"]:
            self.assertIsNone(click_command(raw), raw)

    def test_complete_tool_wrapper(self):
        self.assertEqual(click_command("87, 52]}}\n</tool_call>"), "«click!87,52»")

    def test_edge(self):
        self.assertEqual(
            screen_point(click_command("1000, 1000]}}"), (1920, 1080)), (1919, 1079)
        )

    def test_early_stop(self):
        self.assertEqual(
            screen_point(click_command("500, 250]"), (1920, 1080)), (960, 270)
        )


if __name__ == "__main__":
    unittest.main()
