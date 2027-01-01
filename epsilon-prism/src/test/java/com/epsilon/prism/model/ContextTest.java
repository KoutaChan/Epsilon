package com.epsilon.prism.model;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertSame;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.types.DataType;
import com.epsilon.base.torch.Torch;
import org.testng.annotations.Test;

public class ContextTest {

  @Test
  public void repeatedInputsReturnToTheirOwnerAndOnlyTheOutputSurvives() {
    try (var manager = Torch.cpu();
        var working = manager.newSubManager()) {
      var input = manager.create(new float[] {2, 3});
      var context = new Context(working, DataType.FLOAT32);
      var temporary = new NDArray[1];
      var output =
          context.scoped(
              scope -> {
                temporary[0] = input.square();
                return temporary[0].add(input);
              },
              input,
              null,
              input);
      assertTrue(temporary[0].isReleased());
      assertSame(input.getManager(), manager);
      assertSame(output.getManager(), working);
      assertEquals(output.toFloatArray(), new float[] {6, 12});
    }
  }

  @Test
  public void aFailedScopeRestoresInputsAndReleasesIntermediates() {
    try (var manager = Torch.cpu()) {
      var input = manager.create(3f);
      var context = new Context(manager, DataType.FLOAT32);
      var temporary = new NDArray[1];
      var problem = new IllegalStateException("Stopped inside the layer");
      var failure =
          expectThrows(
              IllegalStateException.class,
              () ->
                  context.scoped(
                      scope -> {
                        temporary[0] = input.add(1);
                        throw problem;
                      },
                      input));
      assertSame(failure, problem);
      assertSame(input.getManager(), manager);
      assertEquals(input.getFloat(), 3f);
      assertTrue(temporary[0].isReleased());
    }
  }
}
