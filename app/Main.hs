module Main where
import Numeric.LinearAlgebra.HMatrix as HM
import Data.Fixed(mod')
import System.Random

type Wl = Matrix Double
type Bl = Vector Double
type NN = [Layer]
type Activation = Matrix Double -> Matrix Double

data Layer = Layer
 { weights :: Wl
 , biases :: Bl
 , activation :: (Activation,Activation)
 , zw :: Matrix Double 
 , gz :: Matrix Double
 , ain :: Matrix Double
 }

trainNN :: Integer -> Matrix Double -> Matrix Double -> NN -> NN
trainNN n x y nn = trainNN' n x (tr y) nn
trainNN' 0 _ _ nn = nn
trainNN' n x y nn = trainNN' (n-1) x y nnn
 where
   fm = forwardprop x nn
   nnn = reverse $ backwardprop (dEbydy y (gz (last fm))) (reverse fm)

xTrain :: Matrix Double
yTrain :: Matrix Double
xTrain = fromLists $ map (\x -> [pifi x / pi]) [1..1000]
yTrain = fromLists $ map (\x -> [sin (pifi x)]) [1..1000]

pifi :: Double -> Double
pifi x = let y = x `mod'` (2*pi) in if y > pi then y - 2*pi else y

main :: IO ()
main = do
        let model = initializenn [1,32,16,1] [(acttanh,btanh),(acttanh,btanh),(id,id)]
        let tm = trainNN 33000 (tr xTrain) yTrain model
        let pred = forwardprop (fromLists [[0.9]]) tm
        print (gz (last pred))

forwardprop :: Matrix Double -> NN -> NN
forwardprop _ [] = []
forwardprop inp ((Layer w b (fact,bact) _ _ _):xs) =
   let z = (w HM.<> inp) + asColumn b
       aoutput = fact z
   in Layer w b (fact,bact) z aoutput inp : forwardprop aoutput xs


backwardprop :: Matrix Double -> NN -> NN
backwardprop _ [] = []
backwardprop dEdY ((Layer w b (fact,bact) z a ain):xs) =
   Layer fw fb (fact,bact) z a ain : backwardprop dEdX xs
 where
   dZ = cmap (\x -> max (-1e2) (min 1e2 x)) (dEdY * bact a)
   dEdX = tr w HM.<> dZ
   fw = w - 0.00005 * (dZ HM.<> tr ain)
   fb = b - 0.00005 * rowSums dZ 

colSums :: Matrix Double -> Vector Double
colSums m = fromList (map sumElements (toColumns m))

mseloss :: Matrix Double -> Matrix Double -> Double
mseloss preds ys = sumElements (cmap abs (preds - ys)) /  fromIntegral (2 * size (flatten ys))

dEbydy :: Matrix Double -> Matrix Double -> Matrix Double
dEbydy = (-)

softmaxloss :: Matrix Double -> Matrix Double -> Double
softmaxloss ys preds = mean $ cmap ((*(-1)).log) (rowSums $ ys * cmap (max 1e-7) preds)

relu :: Activation
relu = cmap (max 0)

bcrelu :: Activation
bcrelu = cmap (\x -> if x<0 then 0 else 1)

sigmoid :: Activation
sigmoid = cmap (\x -> 1/(1+ exp (-x))) 

softmax :: Activation
softmax mx = 
 let exps = cmap exp mx
     sums = asColumn (rowSums exps)
 in exps/sums

onehot :: [Int] -> Matrix Double
onehot xs =  fromLists (map (\x -> replicate x 0.0 ++ [1.0] ++ replicate (9-x) 0.0) xs)

mean :: Vector Double -> Double
mean v = sumElements v / fromIntegral (size v)

initializenn :: [Int] -> [(Activation,Activation)] -> NN
initializenn sizes acts = [ initl ins outs act | (ins, outs,act) <- zip3 sizes (tail sizes) acts ]

initl :: Int -> Int -> (Activation,Activation) -> Layer
initl inp out act = 
 let w = initw out inp
     b = konst 0 out
 in Layer w b act (konst 0 (out,1)) (konst 0 (out,1)) (konst 0 (out,1)) 

acttanh :: Activation
acttanh = cmap tanh

btanh :: Matrix Double -> Matrix Double
btanh a = 1 - (a * a)

initw :: Int -> Int -> Wl
initw n m = fromLists [[((fromIntegral x + fromIntegral y) / fromIntegral (n + m) - 0.5) * scale | y <- [1..m]] | x <- [1..n]]
  where
    scale = sqrt (6 / fromIntegral (n + m))
    
purerand :: (Double,Double) -> Double
purerand (x,y) = sin (x + y) * 0.01

rowSums :: Matrix Double -> Vector Double
rowSums m = fromList (map sumElements (toRows m))
