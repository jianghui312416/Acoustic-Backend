import unittest

from backworker import backend_worker
from backworker.api_endpoints import analyse_channel_axis
from backworker.api_endpoints.dispatcher import PORTAL_HANDLERS


class ChannelAxisEndpointTests(unittest.TestCase):
    def test_point_and_region_requests_use_hycom(self):
        point = analyse_channel_axis._normalise_request({
            "coordX": 116.0,
            "coordY": 16.0,
            "dataSource": "HYCOM",
            "time": "2025-01-02 12:00:00",
            "srcDepth": 150.0,
        }, backend_worker)
        region = analyse_channel_axis._normalise_request({
            "bottomLeftX": 115.0,
            "bottomLeftY": 15.0,
            "topRightX": 116.0,
            "topRightY": 16.0,
            "dataSource": "HYCOM",
            "time": "2025-01-02 12:00:00",
            "srcDepth": 150.0,
        }, backend_worker)

        self.assertEqual(point["mode"], "point")
        self.assertEqual(region["mode"], "region")
        self.assertEqual(point["dataSource"], "HYCOM")
        self.assertEqual(analyse_channel_axis._region_shape(region), (5, 5))

    def test_channel_axis_is_registered_in_unified_dispatcher(self):
        self.assertIn("AnalyseChannelAxis", PORTAL_HANDLERS)
        self.assertEqual(analyse_channel_axis.SN, 16)


if __name__ == "__main__":
    unittest.main()
