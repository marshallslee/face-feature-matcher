#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

int main(int argc, char** argv) {
    // 실행할 때 --face라는 이름으로 참고할 이미지를 지정해 줘야 한다.
    if (argc < 2 || string(argv[1]).rfind("--face=", 0) != 0) {
        cerr << "./app --face=face.jpg 와 같은 형식으로 사용해야 합니다." << endl;
        return -1;
    }
    string facePath = string(argv[1]).substr(7);

    Mat tmplColor = imread(facePath, IMREAD_COLOR);
    if (tmplColor.empty()) {
        cerr << "[ERROR] cannot read: " << facePath << "\n";
        return -1;
    }

    Mat tmpl = tmplColor, tmplGray, tmplEq;
    if (tmpl.cols > 640) {
        double sc = 640.0 / tmpl.cols;
        resize(tmpl, tmpl, Size(), sc, sc, INTER_AREA);
    }
    cvtColor(tmpl, tmplGray, COLOR_BGR2GRAY);
    Ptr<CLAHE> clahe = createCLAHE(3.0, Size(8,8));
    clahe->apply(tmplGray, tmplEq);

    Ptr<ORB> orb = ORB::create(2000, 1.2f, 8);
    BFMatcher matcher(NORM_HAMMING);

    vector<KeyPoint> kpTmpl;
    Mat descTmpl;
    orb->detectAndCompute(tmplEq, noArray(), kpTmpl, descTmpl);
    if (descTmpl.empty() || kpTmpl.size() < 50) {
        cerr << "[ERROR] not enough features in template\n";
        return -1;
    }

    vector<Point2f> tmplCorners = {
        {0,0}, {(float)tmpl.cols,0}, {(float)tmpl.cols,(float)tmpl.rows}, {0,(float)tmpl.rows}
    };

    VideoCapture cap;
    if (!cap.open(0, CAP_V4L2) && !cap.open(0, CAP_ANY)) {
        cerr << "[ERROR] cannot open camera\n";
        return -1;
    }
    cap.set(CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(CAP_PROP_FRAME_HEIGHT, 720);
    cap.set(CAP_PROP_FPS, 30);

    Mat frame, small, gray, eq, show;
    const float ratio = 0.8f;
    const int minGood = 8, minInl = 10;

    while (true) {
        if (!cap.read(frame) || frame.empty()) break;

        if (frame.cols > 960) {
            double sc = 960.0 / frame.cols;
            resize(frame, small, Size(), sc, sc, INTER_AREA);
        } else small = frame;

        cvtColor(small, gray, COLOR_BGR2GRAY);
        clahe->apply(gray, eq);
        show = small.clone();

        vector<KeyPoint> kpFrame;
        Mat descFrame;
        orb->detectAndCompute(eq, noArray(), kpFrame, descFrame);
        if (descFrame.empty()) {
            imshow("Match", show);
            if ((char)waitKey(1) == 27) break;
            continue;
        }

        vector<vector<DMatch>> knn;
        matcher.knnMatch(descTmpl, descFrame, knn, 2);
        vector<DMatch> good;
        for (auto &m : knn)
            if (m.size() == 2 && m[0].distance < ratio * m[1].distance) good.push_back(m[0]);

        if ((int)good.size() >= minGood) {
            vector<Point2f> src, dst;
            for (auto &g : good) {
                src.push_back(kpTmpl[g.queryIdx].pt);
                dst.push_back(kpFrame[g.trainIdx].pt);
            }
            vector<uchar> inlierMask;
            Mat H = findHomography(src, dst, RANSAC, 4.0, inlierMask);
            if (!H.empty()) {
                int inliers = countNonZero(inlierMask);
                if (inliers >= minInl) {
                    vector<Point2f> proj(4);
                    perspectiveTransform(tmplCorners, proj, H);
                    vector<Point> poly;
                    for (auto &p : proj) poly.emplace_back(cvRound(p.x), cvRound(p.y));
                    polylines(show, poly, true, Scalar(0,0,255), 3, LINE_AA);
                }
            }
        }

        imshow("Match", show);

        // ESC를 눌렀을 때 프로그램이 종료되도록 처리
        if ((char)waitKey(1) == 27) {
            break;
        }
    }
    return 0;
}
