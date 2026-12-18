import unittest
from os import path
from os import rmdir

import luigi

from plantdb.commons import io
from plantdb.commons.fsdb.exceptions import FilesetNotFoundError
from plantdb.commons.testing import DummyDBTestCase
from plantdb.commons.testing import FSDBTestCase
from romitask import FilesetTarget
from romitask import RomiTask
from romitask import ScanConfiguration
from romitask.task import FileByFileTask
from romitask.task import FilesetExists
from romitask.task import ImagesFilesetExists


class TouchFileTask(RomiTask):
    upstream_task = None

    def requires(self):
        return []

    def run(self):
        x = self.output().get()
        y = x.create_file("hello")
        y.write("hello", "txt")


class TestFilesetExists(FilesetExists):
    fileset_id = "testfileset"


class DoNothingTask(RomiTask):
    def requires(self):
        return TestFilesetExists()

    def run(self):
        pass


class ImageIdentityTask(FileByFileTask):
    reader = io.read_image
    writer = io.write_image
    upstream_task = None
    fileset_id = luigi.Parameter(default="images")

    def f(self, x, outfs):
        return x

    def requires(self):
        return ImagesFilesetExists(fileset_id=self.fileset_id)


class TestFilesetTarget(DummyDBTestCase):

    def test_target(self):
        scan = self.db.get_scan("myscan_001")
        target = FilesetTarget(scan, "testfileset2")
        with self.assertRaises(FilesetNotFoundError):
            target.get()
        self.assertFalse(target.exists())
        target.create()
        self.assertFalse(target.exists())  # Target `Fileset` exist but is empty
        self.assertIn("testfileset2", scan.list_filesets())
        fs = scan.get_fileset("testfileset2")
        fs.create_file('dummy_test_file')  # Now target `Fileset` exist and is not empty
        self.assertTrue(target.exists())
        self.assertTrue(target.get() is not None)
        rmdir(path.join(target.scan.db.basedir, target.scan.id, target.fileset_id))


class TestRomiTask(DummyDBTestCase):

    def test_TouchFileTask(self):
        scan = self.db.get_scan("myscan_001")
        # ``RomiTask.output()`` resolves the scan through romitask's module-global
        # ``db`` (only populated by ``ScanParameter.parse`` at config time). Ensure
        # it points at this test's database regardless of earlier test ordering.
        import romitask.task as romitask_task
        romitask_task.db = self.db
        task = TouchFileTask(scan_id=scan.id)
        self.assertFalse(task.complete())
        luigi.build(tasks=[task], local_scheduler=True)
        self.assertTrue(task.complete())


class TestFileByFileTask(FSDBTestCase):

    def test_ImageIdentityTask(self):
        db = self.get_test_db()
        ScanConfiguration.db = db
        ScanConfiguration.scan_id = "myscan_001"
        ScanConfiguration.scan = self.get_test_scan()
        fs = ScanConfiguration.scan.create_fileset("testfileset")
        fs.create_file("dummy_test_file")
        # task = ImageIdentityTask(fileset_id="testfileset")
        # self.assertFalse(task.complete())
        # luigi.build(tasks=[task], local_scheduler=True)
        # self.assertTrue(task.complete())
        luigi.build(tasks=[ImageIdentityTask(fileset_id="testfileset")], local_scheduler=True)


if __name__ == "__main__":
    unittest.main()
