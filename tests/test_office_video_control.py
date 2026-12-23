"""Run-id isolation checks for the file-based video handshake."""
import tempfile
import unittest
from pathlib import Path

from office_nav.simulation.video_control import read_status, write_command


class VideoControlTest(unittest.TestCase):
    def test_command_is_atomic_and_carries_run_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'control.json'
            command_id = write_command(path, 'prepare', 'run-A', output_dir='/tmp/A')
            command = __import__('json').loads(path.read_text())
            self.assertEqual(command['command_id'], command_id)
            self.assertEqual(command['command'], 'prepare')
            self.assertEqual(command['run_id'], 'run-A')
            self.assertFalse(path.with_suffix('.json.tmp').exists())

    def test_missing_status_is_empty(self):
        self.assertEqual(read_status('/definitely/missing/video_status.json'), {})


if __name__ == '__main__':
    unittest.main()
