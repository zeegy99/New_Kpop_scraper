import numpy as np
import cv2 as cv 

img = cv.imread('photos/stella_hearts2hearts/stella_hearts2hearts_0_50.jpg')

cv.namedWindow("new_img", cv.WINDOW_NORMAL)
cv.namedWindow("original img", cv.WINDOW_NORMAL)
cv.namedWindow("piss", cv.WINDOW_NORMAL)



#Question 1: img.shape, img.dtype, img.shape returns (height, width, channels)
#Q2: Nonetype object has no attribute: Imread returns None and then img.dtype doesn't work
#Solution: if img is NOne: raise FileNotFoundError
#Q3: Imshow looks wrong because it expects BGR and when I pass in temp it gives RGB.
#Q3b: Pytorch, TF, HuggingFace are trained on RGB, so will need to convert

# alternate = cv.cvtColor(img, cv.COLOR_BGR2RGB)
# print(temp.flags['C_CONTIGUOUS']) #False
# print(alternate.flags['C_CONTIGUOUS']) #True
# print(np.array_equal(alternate, temp))

#C_CONTIGUOUS tells you whether images pixel data is stored in
#single, unbroken block of memory in row-major order

'''
cv.imshow("test", temp)
cv.waitKey(0)
cv.imshow("test2", img)
cv.waitKey(0)
cv.imshow("test3", alternate)
cv.waitKey(0)
cv.destroyAllWindows()

#Img is row, col, and for each value in there it is [BGR]
'''


#Q4:
#I don't know, I read online that it is [y, x]? Don't understand
#It looks like #height, width


#Q5 ok understood. Green is weighted the    most b/c it is the most visible to us
#It is mod 256 so issues occur with addition.

#Q6: Sizing and resizing
print("Original img", img.shape) 

new_img = img.copy()


y = img.shape[0]
x = img.shape[1]

print(y, x)
def pyramid(y, x):
    while y > 24 or x > 24:
        new_img = cv.resize(new_img, None, fx = 0.8, fy = 0.8)
        x, y = new_img.shape[1], new_img.shape[0]
        print("new img shape", new_img.shape)

#Q6: A pyramid can shrink a 300x300 face down to 24x24, then 
#Once it detects the face you blow up the detection to size 300x300?


#Q7
'''
#3x3 box blur
#The Sobel Kernel highlights light
partial_image = cv.resize(new_img, None, fx = .1, fy = .1)
print(img.shape) #2160 x 3840, each of these pixels has BGR

def blur():
        
    box_blur = partial_image.copy()
    print(box_blur.shape)
    rows = partial_image.shape[0]
    cols = partial_image.shape[1]
    for r in range(rows - 2):
        for c in range(cols - 2):
            # print(c)
            # print(img[r][c])

            for color in range(3):
                sm = 0
                for row in range(3):
                    for col in range(3):
                        
                        adjusted_value = ((partial_image[r + row][c + col][color].astype(int)))
                        sm += adjusted_value

                sm = sm / 9
                box_blur[r + 1][c + 1][color] = sm.astype(np.uint8)
                
    return box_blur
# box_blur = blur()
# print("finished")
kernel = [[1/31**2] * 31 for _ in range(31)]
print(type(kernel))
kernel = np.array(kernel)
sobel_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
print(type(kernel))
adj_sobel = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

dst = cv.filter2D(img.copy(), -1, kernel)
sobel = cv.filter2D(partial_image, -1, sobel_kernel)
up_down_sobel = cv.filter2D(img.copy(), -1, adj_sobel)
#cv.filter2D lets you create custom kernels, seems better than cv.blur
#because you can choose...
#Sobel seems to highlight
# cv_blur = cv.blur(img, (100, 100))
cv.imshow("piss", sobel)
cv.imshow("new_img", up_down_sobel)
cv.waitKey(0)
cv.imshow("original img", new_img)
cv.waitKey(0)
cv.destroyAllWindows()
'''
