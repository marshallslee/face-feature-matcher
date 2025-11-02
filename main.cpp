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
        cerr << "잘못된 파일입니다. " << facePath << endl;
        return -1;
    }

    Mat tmpl = tmplColor, tmplGray, tmplEq;
    
    // 이미지의 너비가 640픽셀을 초과할 경우 축소
    if (tmpl.cols > 640) {
        double sc = 640.0 / tmpl.cols;
        resize(tmpl, tmpl, Size(), sc, sc, INTER_AREA);
    }
    // 그레이스케일로 이미지 변환
    cvtColor(tmpl, tmplGray, COLOR_BGR2GRAY);

    // 밝기 및 대비 보정
    Ptr<CLAHE> clahe = createCLAHE(3.0, Size(8,8));
    clahe->apply(tmplGray, tmplEq);

    // 특징 추출
    Ptr<ORB> orb = ORB::create(2000, 1.2f, 8);
    BFMatcher matcher(NORM_HAMMING);

    vector<KeyPoint> kpTmpl;
    Mat descTmpl;
    orb->detectAndCompute(tmplEq, noArray(), kpTmpl, descTmpl);
    if (descTmpl.empty() || kpTmpl.size() < 50) {
        cerr << "사진에서 특징 추출을 하지 못했습니다." << endl;
        return -1;
    }

    vector<Point2f> tmplCorners = {
        {0,0}, 
        {(float) tmpl.cols,0}, 
        {(float) tmpl.cols, (float) tmpl.rows}, 
        {0, (float) tmpl.rows}
    };

    VideoCapture cap;
    if (!cap.open(0, CAP_V4L2) && !cap.open(0, CAP_ANY)) {
        cerr << "카메라를 실행하지 못함." << endl;
        return -1;
    }

    cap.set(CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(CAP_PROP_FRAME_HEIGHT, 720);
    cap.set(CAP_PROP_FPS, 60);

    // frame: 카메라가 제공한 원본 프레임 (BGR)
    // small: 성능 및 안정성을 위해 축소할 프레임
    // gray: small을 grayscale로 변환할 때 활용
    // eq: gray에 CLAHE를 이용해 보정
    // show: 화면에 그릴 표시용 복사본 
    Mat frame, small, gray, eq, show;
    const float ratio = 0.8f;

    // 호모그래피 사용을 위해 필요한 minimum reliable matches
    const int minReliable = 8;

    // RANSAC 후 모델이 유효하다고 판단할 최소 inlier 수
    const int minInl = 10;

    while (true) {

        // 읽어들이는 프레임이 없으면 종료.
        if (!cap.read(frame) || frame.empty()) {
            break;
        }

        if (frame.cols > 960) {
            double sc = 960.0 / frame.cols;
            resize(frame, small, Size(), sc, sc, INTER_AREA);
        } else {
            small = frame;
        }

        cvtColor(small, gray, COLOR_BGR2GRAY);
        clahe->apply(gray, eq);
        show = small.clone();

        vector<KeyPoint> kpFrame;
        Mat descFrame;
        orb->detectAndCompute(eq, noArray(), kpFrame, descFrame);
        if (descFrame.empty()) {
            imshow("Match", show);
            if ((char)waitKey(1) == 27) {
                break;
            }
            continue;
        }

        vector<vector<DMatch>> knn;
        matcher.knnMatch(descTmpl, descFrame, knn, 2);

        // Lowe ratio test를 통과한 신뢰 매치 목록
        vector<DMatch> reliableMatches;
        for (auto &m : knn)
            if (m.size() == 2 && m[0].distance < ratio * m[1].distance) reliableMatches.push_back(m[0]);

        if ((int) reliableMatches.size() >= minReliable) {
            vector<Point2f> src, dst;
            for (auto &match : reliableMatches) {
                src.push_back(kpTmpl[match.queryIdx].pt);
                dst.push_back(kpFrame[match.trainIdx].pt);
            }
            vector<uchar> inlierMask;
            Mat H = findHomography(src, dst, RANSAC, 4.0, inlierMask);

            // 호모그래피 계산이 유효한 경우
            if (!H.empty()) {

                // 실제 일치하는 매칭점이 몇개인가
                int inliers = countNonZero(inlierMask);

                if (inliers >= minInl) {
                    vector<Point2f> proj(4);
                    perspectiveTransform(tmplCorners, proj, H);
                    vector<Point> poly;
                    for (auto &p : proj) poly.emplace_back(cvRound(p.x), cvRound(p.y));

                    // 빨간색으로 테두리 그림
                    polylines(show, poly, true, Scalar(0,0,255), 3, LINE_AA);
                }
            }
        }

        imshow("Match", show);

        // ESC를 눌렀을 때 프로그램이 종료되도록 처리
        if ((char) waitKey(1) == 27) {
            break;
        }
    }
    return 0;
}
